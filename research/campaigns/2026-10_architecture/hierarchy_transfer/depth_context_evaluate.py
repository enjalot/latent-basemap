"""All fixed secondary-view comparisons and candidate-competition accounting."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_context_math import PREFIX, N, Q, BUDGETS, SEED, Inputs, columns, view_scores, bytes_guard
from depth_wide_math import completed, TRUTH
from followup_stats import analyze
from scaled_math import timing_gate


def recipe_costs(main, placed, dimension):
    mapping = dict(target='fine64_refit', shuffled='fine64_refit', exclusive64='fine64_refit',
                   fine16='fine16', target_policy='policy64', target_three='policy_three', flat413='flat413', flat563='flat563')
    costs = {}
    for label, inherited in mapping.items():
        cost = copy.deepcopy(main['full_recipe_costs'][inherited])
        augmented = label in ['target', 'shuffled', 'target_policy', 'target_three']
        count = placed['extra_copies_per_arm'] if augmented else 0
        cost.update(inherited_recipe=inherited, extra_reference_copies=count,
                    secondary_coordinate_id_destination_bytes=count*(4*dimension+5),
                    original_primary_and_query_placement_seconds=cost['recorded_full_panel_placement_seconds'],
                    isolated_secondary_search_seconds=None if augmented else 0,
                    isolated_secondary_placement_seconds=None if augmented else 0,
                    joint_secondary_search_seconds_nonadditive=placed['source_seconds'] if augmented else None,
                    joint_secondary_placement_seconds_nonadditive=placed['sum_union_placement_call_seconds'] if augmented else None,
                    joint_secondary_stage_seconds_nonadditive=placed['seconds'] if augmented else None)
        cost['reference_coordinate_route_bytes'] += count*(4*dimension+5)
        if augmented: cost['recorded_full_panel_placement_seconds'] = None
        cost['scope'] = 'Full inherited fit work and original primary/query placement retained. Each extra copy adds coordinates, uint32 canonical ID and uint8 destination. Source embeddings/indexes and metadata excluded. Joint union placement/search across two arms is observed but nonadditive; isolated arm and complete end-to-end runtime unknown. Query placements unchanged.'
        costs[label] = cost
    return costs


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2): return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic(); key = f'{name}-{dimension}d'; root = out/key; root.mkdir(); a = Inputs()
    placed = H/(PREFIX+'placement-v1')/key; pl = a.receipt(placed)
    main = H/'depth-resolution-evaluation-v1'/key; mr = a.receipt(main)
    assert pl['main_evaluation_receipt_sha256'] == sha(main/'complete.json')
    source = H/'depth-resolution-source-v1'/key; sr = a.receipt(source)
    truthroot = H/'source-search-v1'/name; tr = a.receipt(truthroot)
    truth = [a.array(truthroot, f, tr) for f in TRUTH]
    primary = a.array(source, 'route64.u8.npy', sr)
    points = a.array(main, 'per-view64-raw.f32.npy', mr)
    routes = {label: a.array(placed, label+'-secondary.i16.npy', pl) for label in ['target', 'shuffled']}
    scores = {label: np.empty((Q, 4)) for label in routes}
    old_scores = {label: np.empty((Q, 4)) for label in routes}
    coverage = {label: np.empty(Q) for label in routes}
    seen = np.zeros(Q, np.uint8); checks = []
    for window in range(64):
        guard()
        refs = np.flatnonzero(primary[:N] == window); qids = np.flatnonzero(primary[N:] == window)
        positions = a.array(placed, f'w{window:02d}-positions.i32.npy', pl)
        extra = a.array(placed, f'w{window:02d}-coordinates.f32.npy', pl)
        populations = {}; diagnostics = {}
        for label, route in routes.items():
            mask = route[positions] == window
            allrefs = np.r_[refs, positions[mask]]; coordinates = np.r_[points[refs], extra[mask]]
            populations[label] = len(allrefs)
            if len(qids):
                values, old_values, cov, check = view_scores(allrefs, coordinates, len(refs), qids, points[N+qids], truth)
                scores[label][qids], old_scores[label][qids], coverage[label][qids] = values, old_values, cov
                diagnostics[label] = check
        assert populations['target'] == populations['shuffled']
        seen[qids] += 1; checks.append(dict(window=window, queries=len(qids), candidate_counts=populations, checks=diagnostics))
    assert np.all(seen == 1)
    for label, inherited in [('exclusive64', 'fine64_refit'), ('fine16', 'fine16'), ('flat413', 'flat413'), ('flat563', 'flat563')]:
        scores[label] = a.array(main, inherited+'-recall.f64.npy', mr)
    cv64 = a.array(main, 'source-coverage64.f64.npy', mr); cv16 = a.array(main, 'source-coverage16.f64.npy', mr)
    components = {}
    for label in routes:
        assert np.all(coverage[label] >= cv64-1e-13) and np.all(coverage[label] <= cv16+1e-13)
        assert np.all(old_scores[label] <= scores['exclusive64']+1e-13)
        competition = old_scores[label]-scores['exclusive64']; recovered = scores[label]-old_scores[label]
        assert np.all(recovered >= -1e-13)
        np.testing.assert_allclose(competition+recovered, scores[label]-scores['exclusive64'], rtol=0, atol=1e-15)
        components[label] = dict(competition_delta_mean=competition.mean(0).tolist(),
                                 newly_eligible_truth_recovery_mean=recovered.mean(0).tolist(),
                                 source_coverage_mean=float(coverage[label].mean()),
                                 source_coverage_gain_mean=float((coverage[label]-cv64).mean()))
        for suffix, values in [('old-truth-recall', old_scores[label]), ('source-coverage', coverage[label])]:
            np.save(root/f'{label}-{suffix}.f64.npy', values)
    large = H/'large-evaluation-v1'/key; lr = a.receipt(large)
    parent = a.array(large, 'flat263-long-recall.f64.npy', lr)
    scores['target_policy'] = np.column_stack([scores['target'][:, 0], parent[:, 1:]])
    scores['target_three'] = np.column_stack([scores['target'][:, 0], scores['fine16'][:, 1], parent[:, 2:]])
    for label, values in scores.items(): np.save(root/(label+'-recall.f64.npy'), values)
    delta = np.column_stack([scores[c['candidate']][:, BUDGETS.index(c['budget'])]-scores[c['control']][:, BUDGETS.index(c['budget'])] for c in columns()])
    assert delta.shape == (Q, 24); np.save(root/'query-delta.f64.npy', delta)
    inference = analyze(name, key, delta, columns(), SEED, root)
    for j, record in enumerate(inference['contrasts']):
        record['loss_fraction'] = float(np.mean(delta[:, j] < -1e-13)); record['gain_fraction'] = float(np.mean(delta[:, j] > 1e-13))
    transitions = {}
    for label in ['target_policy', 'target_three']:
        diff = np.diff(scores[label], axis=1)
        transitions[label] = [dict(from_budget=x, to_budget=y, mean_delta=float(diff[:, j].mean()),
                                   loss_fraction=float(np.mean(diff[:, j] < -1e-13)), quantiles=np.quantile(diff[:, j], [0, .05, .5, .95, 1]).tolist())
                              for j, (x, y) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))]
    record = dict(status='complete', utc=now(), name=name, dimension=dimension, seconds=time.monotonic()-tick,
                  references=N, queries=Q, inference=inference, transitions=transitions, mass_components=components,
                  score_means={label: values.mean(0).tolist() for label, values in scores.items()},
                  full_recipe_costs=recipe_costs(mr, pl, dimension), view_checks=checks,
                  query_motion_unchanged=True, main_query_motion_receipt_sha256=sha(main/'complete.json'),
                  primary_coordinates_unchanged=True, bindings=a.bindings,
                  files={p.name: sha(p) for p in root.glob('*.npy')}, fresh_query_access=False,
                  scope='Exploratory fixed64fits and unchanged query/primary positions. Equal per-view copy-count shuffle isolates destination association conditional on eligibility. Old-truth competition plus newly eligible truth recovery is an exact additive decomposition at these fixed coordinates. No new production nomination or continuous zoom claim.')
    write(root/'complete.json', record); bytes_guard()
    return dict(name=name, dimension=dimension, seconds=record['seconds'], receipt_sha256=sha(root/'complete.json'))


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); write(out/'intent.json', intent)
    assert intent['contrasts'] == columns()
    for stage in ['depth-resolution-audit-v1', PREFIX+'placement-v1']: completed(a, stage)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*cases[0], str(out))]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 2700)
    write(out/'first-case-timing.json', dict(status='passed', utc=now(), **gate))
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result()); write(out/'progress.json', dict(status='depth_context_evaluation', utc=now(), complete=len(records), total=8))
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=records,
                                   expected_contrasts=192, stage_bindings=a.bindings, first_case_timing_gate=gate,
                                   artifact_bytes=bytes_guard(), fresh_query_access=False))


if __name__ == '__main__': run()
