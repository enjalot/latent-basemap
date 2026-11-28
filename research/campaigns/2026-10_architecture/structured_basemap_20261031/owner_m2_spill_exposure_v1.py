"""Original M2 R3 accepted exposure and negative-event diagnostics.

Consumes both saved production endpoints and their accepted digest tapes. No
event replay, refit, new sampling law, or development-dependent selection.
"""
from pathlib import Path
import gc
import hashlib
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_r4_truth_v1 import bundle


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def describe(values):
    values = np.asarray(values, np.float64)
    return dict(count=len(values), minimum=float(values.min()) if len(values) else None,
        maximum=float(values.max()) if len(values) else None,
        mean=float(values.mean()) if len(values) else None,
        quantiles=np.quantile(values, [0, .01, .05, .5, .95, .99, 1], method='higher').tolist()
        if len(values) else None, quantile_probabilities=[0, .01, .05, .5, .95, .99, 1],
        convention='Descriptive natural population; NumPy higher quantiles. No new decision gate.')


def view_endpoints(views, edge_index, a, b, families, size):
    """Exact per-view distinct vertices and families, not sums of global totals."""
    encoded = np.unique(np.r_[views.astype(np.int64) * size + a[edge_index],
                               views.astype(np.int64) * size + b[edge_index]])
    labels, rows = encoded // size, encoded % size
    vertices = np.bincount(labels, minlength=256)
    family_pairs = np.unique(labels * size + families[rows])
    family_counts = np.bincount(family_pairs // size, minlength=256)
    return vertices, family_counts


def tape_chains(fit, arm, endpoints, torch):
    raw = Path(checked(fit['accepted_tapes'][arm])).read_bytes()
    start = fit['successful_updates_each'] - fit['updates_this_invocation']
    if len(raw) != fit['updates_this_invocation'] * 32:
        raise ValueError('Accepted tape length differs from committed invocation')
    chain = '0' * 64
    if start:
        previous = torch.load(checked(fit['resumed_from']), map_location='cpu', weights_only=False)
        if previous['updates'] != start:
            raise ValueError('Resume tape cursor differs')
        chain = previous['state'][arm]['chain']
        del previous
    result = {}
    for offset in range(0, len(raw), 32):
        chain = hashlib.sha256(bytes.fromhex(chain) + raw[offset:offset + 32]).hexdigest()
        update = start + offset // 32 + 1
        if update in endpoints:
            result[update] = chain
    if chain != fit['event_hash_chains'][arm]:
        raise ValueError('Actual accepted tape chain differs from final fit')
    return result, dict(tape=fit['accepted_tapes'][arm], start_update=start,
        end_update=fit['successful_updates_each'], complete_current_segment=True,
        earlier_endpoint_limitation='Earlier checkpoint remains bound but is outside this invocation tape.' if start else None)


def run(spec, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    test_vertices, test_families = view_endpoints(np.array([1, 2, 2]), np.array([0, 1, 2]),
        np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([0, 0, 1, 2]), 4)
    if test_vertices[1:3].tolist() != [2, 3] or test_families[1:3].tolist() != [1, 3]:
        raise AssertionError('Distinct per-view source-family exposure fixture failed')
    prepared = read(checked(spec['preparation_result']))['result']
    fit = read(checked(spec['fit_result']))['result']
    source = read(checked(prepared['source']))['result']
    if fit['pilot'] or fit['successful_updates_each'] != 65536 or fit['scientific'] != spec['scientific']:
        raise ValueError('Original complete three-arm full production fit required')
    if fit['preparation'] != spec['preparation_result']:
        raise ValueError('Original preparation identity differs')
    a, b, weights = [array(source['graph'][k]) for k in ('a', 'b', 'weight')]
    ids = array(source['roles']['train']['ids'])
    family_ids = array(source['roles']['train']['families'])
    _, family = np.unique(family_ids, return_inverse=True)
    if len(ids) != 1000000:
        raise ValueError('Full original million-row training population required')
    chains, tape_records = {}, {}
    for arm in ('B', 'T', 'O'):
        chains[arm], tape_records[arm] = tape_chains(fit, arm, (16384, 65536), torch)
    results = {}
    for update in (16384, 65536):
        checkpoint = Path(checked(fit['exports'][f'B-u{update}'])).parent / f'checkpoint-u{update}.pt'
        checkpoint_binding = bind(checkpoint)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['updates'] != update or saved['pilot'] or saved['scientific'] != spec['scientific']:
            raise ValueError('Original endpoint checkpoint identity differs')
        if saved['preparation'] != spec['preparation_result']:
            raise ValueError('Endpoint preparation identity differs')
        endpoint = {}
        for arm in ('B', 'T', 'O'):
            state = saved['state'][arm]
            independently_verified = update in chains[arm]
            if independently_verified and state['chain'] != chains[arm][update]:
                raise ValueError('Endpoint accepted chain differs from retained tape')
            table = prepared['tables'][arm]['arrays']
            edge_index, views, eligible, eligible_vertices = [array(table[k]) for k in
                ('edge_index', 'view', 'eligible_unique_edges', 'eligible_endpoints')]
            seen_edges = np.asarray(state['edge_seen'], bool)
            seen_events = np.asarray(state['expanded_event_seen'], bool)
            counts = np.asarray(state['vertex_counts'])
            if seen_edges.shape != a.shape or seen_events.shape != edge_index.shape or counts.shape != ids.shape:
                raise ValueError('Original full exposure counter shapes differ')
            if not np.array_equal(np.flatnonzero(seen_edges), np.unique(edge_index[seen_events])):
                raise ValueError('Expanded-event and unique-edge exposure disagree')
            eligible_mask = np.zeros(len(a), bool)
            eligible_mask[eligible] = True
            if np.any(seen_edges & ~eligible_mask):
                raise ValueError('Seen positive edge lies outside original eligibility')
            endpoints = np.zeros(len(ids), bool)
            endpoints[a[seen_edges]] = True
            endpoints[b[seen_edges]] = True
            if not np.array_equal(endpoints, counts > 0):
                raise ValueError('Accepted graph and endpoint counter unions disagree')
            stats = state['statistics']
            if stats['positive_events'] != 1024 * update or stats['negative_events'] != 9216 * update:
                raise ValueError('Original positive/negative event counts differ')
            if int(counts.sum(dtype=np.uint64)) != 2048 * update or int(np.sum(state['view_counts'])) != 1024 * update:
                raise ValueError('Accepted positive occurrence sums differ')
            eligible_n, eligible_f = view_endpoints(views, edge_index, a, b, family, len(ids))
            exposed_n, exposed_f = view_endpoints(views[seen_events], edge_index[seen_events], a, b, family, len(ids))
            original_edges_per_view = np.bincount(views.astype(np.int64), minlength=256)
            seen_edges_per_view = np.bincount(views[seen_events].astype(np.int64), minlength=256)
            populated = eligible_n > 0
            fractions = np.full(256, np.nan)
            fractions[populated] = exposed_n[populated] / eligible_n[populated]
            family_fractions = np.full(256, np.nan)
            family_fractions[eligible_f > 0] = exposed_f[eligible_f > 0] / eligible_f[eligible_f > 0]
            coverage = float(np.mean(counts[eligible_vertices] > 0))
            denominator = int(stats['negative_events'])
            folder = out / 'retained' / f'{arm}-u{update}'
            folder.mkdir()
            arrays = dict(eligible_positive_vertices=eligible_n, exposed_positive_vertices=exposed_n,
                eligible_positive_families=eligible_f, exposed_positive_families=exposed_f,
                positive_vertex_fraction=fractions, positive_family_fraction=family_fractions,
                eligible_edges=original_edges_per_view, exposed_edges=seen_edges_per_view,
                positive_event_occurrences=np.asarray(state['view_counts']),
                positive_endpoint_occurrences=counts, graph_seen_packed=np.packbits(seen_edges))
            write(folder / 'arrays.json', bundle(folder / 'arrays.npz', arrays))
            total_weight = float(np.sum(weights[eligible], dtype=np.float64))
            seen_weight = float(np.sum(weights[seen_edges], dtype=np.float64))
            endpoint[arm] = dict(checkpoint=checkpoint_binding, accepted_chain=state['chain'],
                endpoint_chain_reconstructed=independently_verified, accepted_tape=tape_records[arm],
                eligible_positive_vertices=len(eligible_vertices), positive_vertices_seen=int(endpoints.sum()),
                eligible_positive_vertex_fraction=coverage,
                original_underexposed_flag=bool(coverage < .90),
                unique_original_edges_eligible=len(eligible), unique_original_edges_seen=int(seen_edges.sum()),
                expanded_edge_view_records=len(edge_index), expanded_edge_view_records_seen=int(seen_events.sum()),
                eligible_original_graph_weight=total_weight, seen_original_graph_weight=seen_weight,
                original_graph_weight_fraction=seen_weight / total_weight if total_weight else None,
                eligible_positive_families=int(np.unique(family_ids[eligible_vertices]).size),
                positive_families_seen=int(np.unique(family_ids[endpoints]).size),
                per_view_endpoint_fraction=describe(fractions[populated]),
                per_view_family_fraction=describe(family_fractions[eligible_f > 0]),
                views_below_90_percent=np.flatnonzero(populated & (fractions < .90)).tolist(),
                positive_endpoint_occurrence_distribution=describe(counts[eligible_vertices]),
                negative_event_statistics=stats,
                known_positive_negative_fraction=stats['known_positive_negatives'] / denominator,
                same_family_negative_fraction=stats['same_family_negatives'] / denominator,
                repeated_ordered_negative_fraction_within_update=stats['repeated_negative_occurrences_within_update'] / denominator,
                negative_attempts_per_accepted_event=stats['negative_attempts'] / denominator,
                arrays=bind(folder / 'arrays.json'),
                interpretation='Original graph weight counted once per undirected edge. Expanded view records and per-view families are separate measures. Negative diagnostics retain the original rejection law; no post-hoc filtering or reweighting. Exposure is not convergence.')
            del edge_index, views, eligible, eligible_vertices, arrays
            gc.collect()
        results[str(update)] = endpoint
        write(out / 'progress.json', dict(completed_endpoints=list(results)))
        del saved
        gc.collect()
    learning = {arm: dict(positive_endpoint_fraction_change=
        results['65536'][arm]['eligible_positive_vertex_fraction'] - results['16384'][arm]['eligible_positive_vertex_fraction'],
        additional_distinct_edges=results['65536'][arm]['unique_original_edges_seen'] - results['16384'][arm]['unique_original_edges_seen'])
        for arm in ('B', 'T', 'O')}
    return dict(endpoints=results, exposure_learning=learning, scientific=spec['scientific'],
        preparation=spec['preparation_result'], fit=spec['fit_result'],
        scope='Both original common production endpoints and all three distinct head/event tables. Actual accepted counters, graph-weight and source-family exposure; negative diagnostics are descriptive. No refit, event replay, new outcome role or promotion claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        resolve_producers(spec)
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
