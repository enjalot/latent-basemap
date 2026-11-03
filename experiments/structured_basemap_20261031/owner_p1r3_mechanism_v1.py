"""Original R3 hard-probe error, soft/hard gaps, and common boundary cohorts."""
from pathlib import Path
import gc
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_p1r3_profiles_v1 import distribution
from .owner_r4_assets_v1 import save_array
from . import p1r3_probes_v1 as probes


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def hard_error(t_binding, path, probe, retained):
    if probe.get('status') != 'complete':
        return dict(status='undefined_original_hard_tree_prerequisite', reason=probe,
                    decision_qualified=False)
    mean, basis = [array(probe[k]) for k in ('mean_fp32', 'basis_fp32')]
    u, zero = probes.source_u(array(t_binding))
    residual = probes.residuals(u, mean, basis)
    selected = residual[np.arange(len(u)), path[:, 3] - 15]
    if not np.isfinite(selected).all():
        raise FloatingPointError('Actual exported-probe error is not finite')
    return dict(status='complete', E=save_array(retained / 'hard-selected-E.npy', selected),
        all_leaf_residual=save_array(retained / 'hard-probe-all-leaf-residual.npy', residual),
        zero_source_norm_rows=zero, distribution=distribution(selected),
        decision_qualified=bool(probe['qualified'] and probe['hard_qualification']['qualified']),
        probe_kind='Own actual half/final hard-probe FP32 export, ordered FP64 residual/4; no best-leaf choice.')


def boundary(logits, paths, weights, bias, ids):
    norm2 = weights[:, 0].astype(np.float64) ** 2
    for col in range(1, 32):
        norm2 += weights[:, col].astype(np.float64) ** 2
    norms = np.sqrt(norm2)
    parent = np.column_stack((np.zeros(len(paths), np.int64), paths[:, :3]))
    visited = np.asarray(logits, np.float64)[np.arange(len(paths))[:, None], parent]
    denominator = norms[parent]
    margin = np.full(visited.shape, np.inf, np.float64)
    nonzero = denominator > 0
    margin[nonzero] = np.abs(visited[nonzero]) / denominator[nonzero]
    margin[(denominator == 0) & (bias[parent] == 0)] = 0.
    statistic = np.min(margin, axis=1)
    if np.isnan(statistic).any():
        raise ValueError('Undefined common boundary statistic')
    order = np.lexsort((ids, statistic))
    quartile = np.empty(len(ids), np.int8)
    quartile[order] = (4 * np.arange(len(ids)) // len(ids)).astype(np.int8)
    return statistic, quartile == 0


def uniform_gaps(entry, frozen_probe):
    soft = array(entry['soft'], 'r')
    paths = array(entry['path'], 'r')
    residual = array(frozen_probe['residuals_fp64'], 'r')
    rounded = array(frozen_probe['residuals_fp32'], 'r')
    n = len(soft)
    eta = np.empty((n, 4), np.float64)
    entropy = np.empty(n, np.float64)
    gap = np.empty(n, np.float64)
    cache_gap = np.empty(n, np.float64)
    bound = np.empty(n, np.float64)
    hard_cost = np.empty(n, np.float64)
    soft_cost = np.empty(n, np.float64)
    soft_load_parts = []
    max_sum_error = 0.
    for first in range(0, n, 8192):
        end = min(first + 8192, n)
        p = np.asarray(soft[first:end], np.float64)
        d = np.asarray(residual[first:end], np.float64)
        dc = np.asarray(rounded[first:end], np.float64)
        selected = paths[first:end, 3] - 15
        rows = np.arange(end - first)
        soft_load_parts.append(np.sum(p, axis=0, dtype=np.float64))
        entropy[first:end] = -np.sum(p * np.log(np.where(p > 0, p, 1.)), axis=1, dtype=np.float64)
        max_sum_error = max(max_sum_error, float(np.abs(p.sum(1) - 1.).max()))
        for depth in range(1, 5):
            prefixes = p.reshape(len(p), 2 ** depth, 16 // (2 ** depth)).sum(2, dtype=np.float64)
            eta[first:end, depth - 1] = 1. - prefixes[rows, paths[first:end, depth - 1] - (2 ** depth - 1)]
        hard_cost[first:end] = d[rows, selected]
        soft_cost[first:end] = np.sum(p * d, axis=1, dtype=np.float64)
        gap[first:end] = soft_cost[first:end] - hard_cost[first:end]
        cache_gap[first:end] = np.sum(p * dc, axis=1, dtype=np.float64) - dc[rows, selected]
        bound[first:end] = eta[first:end, 3] * (d.max(1) - d.min(1))
    soft_load = np.sum(np.asarray(soft_load_parts), axis=0, dtype=np.float64)
    result = dict(rows=n, soft_leaf_mass=soft_load.tolist(),
        hard_leaf_rows=np.bincount(paths[:, 3] - 15, minlength=16).tolist(),
        entropy=distribution(entropy), eta_by_depth=[distribution(eta[:, i]) for i in range(4)],
        frozen_probe_soft_cost=distribution(soft_cost), frozen_probe_hard_selected_cost=distribution(hard_cost),
        soft_minus_hard_export_residual=distribution(gap), soft_minus_hard_FP32_cache=distribution(cache_gap),
        measured_range_bound=distribution(bound), max_abs_gap_minus_range_bound=float(np.max(np.abs(gap) - bound)),
        saved_soft_partition_max_abs_error=max_sum_error,
        scope='Uniform over all original training1M rows. Same frozen probe used by the preceding routing block; hard refit E is separate. FP32 soft leaves promoted FP64 for descriptive reductions. Rounded probabilities need not sum to exact one; bound residual records this drift without redefining a scientific gate.')
    for value in (soft, paths, residual, rounded):
        value._mmap.close()
    return result


def edge_gaps(entry, graph):
    soft = array(entry['soft'], 'r')
    paths = array(entry['path'], 'r')
    left, right, weight = [array(graph['graph_arrays'][k], 'r') for k in ('left', 'right', 'weight')]
    ordinals = array(graph['arrays']['positive_ordinals'], 'r')
    subtotals, masses = [], []
    for first in range(0, len(ordinals), 20000):
        indices = np.asarray(ordinals[first:first + 20000], np.int64)
        a, b = left[indices], right[indices]
        w = weight[indices].astype(np.float64)
        pa, pb = np.asarray(soft[a], np.float64), np.asarray(soft[b], np.float64)
        ha, hb = paths[a], paths[b]
        values = np.zeros((4, 4), np.float64)
        for depth in range(1, 5):
            qa = pa.reshape(len(pa), 2 ** depth, 16 // (2 ** depth)).sum(2, dtype=np.float64)
            qb = pb.reshape(len(pb), 2 ** depth, 16 // (2 ** depth)).sum(2, dtype=np.float64)
            same_soft = np.sum(qa * qb, axis=1, dtype=np.float64)
            same_hard = ha[:, depth - 1] == hb[:, depth - 1]
            row = np.arange(len(a))
            eta = 2. - qa[row, ha[:, depth - 1] - (2 ** depth - 1)] - qb[row, hb[:, depth - 1] - (2 ** depth - 1)]
            for col, observed in enumerate((same_soft, same_hard, np.abs(same_soft - same_hard), eta)):
                values[depth - 1, col] = np.sum(w * observed, dtype=np.float64)
        subtotals.append(values)
        masses.append(float(np.sum(w, dtype=np.float64)))
    total = math.fsum(masses)
    expected = graph['alias_audit']['total_weight_fsum']
    if not math.isclose(total, expected, rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError('Original directed edge-weight denominator differs')
    sums = np.asarray([[math.fsum(x[d, c] for x in subtotals) for c in range(4)] for d in range(4)]) / total
    result = dict(original_directed_records=len(ordinals), original_weight_mass=expected,
        by_depth=[dict(depth=d + 1, soft_coassignment=float(s[0]), hard_coassignment=float(s[1]),
                       signed_soft_minus_hard=float(s[0] - s[1]), mean_absolute_gap=float(s[2]),
                       incidence_weighted_endpoint_eta_bound=float(s[3])) for d, s in enumerate(sums)],
        scope='Complete retained original positive directed graph; weights applied once, original denominator. All cross-window edges remain. This graph-incidence expectation is distinct from uniform-record eta.')
    for value in (soft, paths, left, right, weight, ordinals):
        value._mmap.close()
    return result


def gradient_check(code, router_state, residual, torch):
    from .p1r3_components_v1 import Router
    router = Router().eval()
    router.load_state_dict(router_state)
    router.requires_grad_(False)
    z = torch.tensor(code, dtype=torch.float32, requires_grad=True)
    leaves, prefixes, logits = router(z)
    logits.retain_grad()
    d = torch.tensor(residual, dtype=torch.float32)
    capacity = (leaves * d).sum(1).mean()
    capacity.backward()
    # Conditional subtree costs by a bottom-up recursion; this is independent
    # of autograd's product-of-leaves computation.
    p = torch.sigmoid(logits.detach()).double().numpy()
    costs = [None] * 31
    for leaf in range(16):
        costs[leaf + 15] = residual[:, leaf].astype(np.float32).astype(np.float64)
    for node in range(14, -1, -1):
        costs[node] = (1 - p[:, node]) * costs[2 * node + 1] + p[:, node] * costs[2 * node + 2]
    alpha = [np.ones(len(code))]
    for node in range(15):
        alpha.extend((alpha[node] * (1 - p[:, node]), alpha[node] * p[:, node]))
    expected = np.column_stack([alpha[v] * p[:, v] * (1 - p[:, v]) *
                              (costs[2 * v + 2] - costs[2 * v + 1]) / len(code) for v in range(15)])
    actual = logits.grad.detach().double().numpy()
    weight = router.weight.detach().double().numpy()
    expected_z = expected @ weight
    actual_z = z.grad.detach().double().numpy()
    max_logit = float(np.abs(expected - actual).max())
    max_z = float(np.abs(expected_z - actual_z).max())
    norm = float(np.linalg.norm(actual_z))
    return dict(rows=len(code), alpha_probability_cost_formula_max_abs_error=max_logit,
        code_chain_formula_max_abs_error=max_z, code_gradient_norm=norm,
        beta025_feedback_gradient_norm=.25 * norm,
        formula_within_FP32_rounding=bool(max_logit <= 2e-6 and max_z <= 2e-6),
        saturated_gate_fraction=float(np.mean((p == 0) | (p == 1))),
        scope='Actual saved calibration code, router and frozen FP32 probe residuals; CPU autograd versus independent conditional-cost formula. This checks the capacity derivative, not optimizer convergence or native GPU backward equivalence.')


def run(spec, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = read(checked(spec['base_result']))['result']
    route = read(checked(spec['route_result']))['result']
    probe_result = read(checked(spec['probe_result']))['result']
    frozen_result = read(checked(spec['frozen_probe_result']))['result']
    graph = read(checked(spec['graph_result']))['result']
    if route['updates'] != spec['endpoint']:
        raise ValueError('Wrong saved route endpoint')
    records = {}
    for arm in ('beta0', 'beta025'):
        saved = route['arms'][arm]
        deployment = torch.load(checked(saved['deployment']), map_location='cpu', weights_only=False)
        router_state = deployment['router']
        weights, bias = [router_state[k].numpy() for k in ('weight', 'bias')]
        folder = out / 'retained' / arm
        folder.mkdir()
        hard = probe_result['probes'][arm + '-hard']
        frozen = frozen_result['probes'].get(arm, frozen_result['probes'].get('common'))
        if frozen is None or frozen.get('status') != 'complete':
            raise ValueError('Actual preceding-block frozen probe required')
        panel_records = {}
        for panel, role in (('clean', 'dev'), ('fitted', 'fitted_A')):
            target = folder / panel
            target.mkdir()
            paths = array(saved['roles'][role]['path'])
            entry = hard_error(base['roles'][role]['t'], paths, hard, target)
            ids, families = [array(base['roles'][role][k]) for k in ('ids', 'families')]
            entry.update(query_ids=save_array(target / 'query-ids.npy', ids),
                         query_families=save_array(target / 'query-families.npy', families),
                         path=saved['roles'][role]['path'])
            if arm == 'beta0' and spec['endpoint'] == 40960:
                margins, mask = boundary(array(saved['roles'][role]['logits']), paths, weights, bias, ids)
                entry['common_boundary'] = dict(margin=save_array(target / 'minimum-visited-margin.npy', margins),
                    mask=save_array(target / 'common-boundary-lowest-quarter.npy', mask),
                    queries=int(mask.sum()), scope='Final control route only, rank(minimum visited |logit|/orderedFP64norm, stableID), lowest quarter. Same query mask applies to both arms; not each arm own boundary.')
            panel_records[panel] = entry
        cal = base['roles']['calibration']
        u, _ = probes.source_u(array(cal['t']))
        d = probes.residuals(u, array(frozen['mean_fp32']), array(frozen['basis_fp32']))
        records[arm] = dict(panels=panel_records, uniform=uniform_gaps(saved['roles']['train_A_1000000'], frozen),
            original_edge_measure=edge_gaps(saved['roles']['train_A_1000000'], graph),
            capacity_gradient=gradient_check(array(saved['roles']['calibration']['code']), router_state, d, torch),
            hard_probe_status=hard, frozen_probe_scope=spec['frozen_probe_result'],
            preceding_frozen_probe_name='common' if spec['endpoint'] == 20480 else arm)
        write(out / 'progress.json', dict(completed_arms=list(records), endpoint=spec['endpoint']))
        del saved, deployment, router_state, u, d
        gc.collect()
    return dict(endpoint=spec['endpoint'], arms=records, scientific=spec['scientific'],
        route=spec['route_result'], probes=spec['probe_result'], frozen_probes=spec['frozen_probe_result'],
        scope='Original hard-selected source approximation, uniform and original-edge soft/hard diagnostics, and final-control common boundary cohort. No refit, best-leaf selection, extra model or gate change. These mechanism quantities do not establish displayed3D utility.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        if any(v['num_threads'] != 1 for v in threadpool_info()):
            raise RuntimeError('Single-thread BLAS required')
        resolve_producers(spec)
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
