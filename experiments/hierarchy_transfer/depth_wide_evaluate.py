"""Evaluate all frozen depth effects on expanded candidates and source truth."""
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_wide_math import PREFIX, OLD, NREF, Q, BUDGETS, SEED, TRUTH, Inputs, columns, contrasts, routed_scores, completed, bytes_guard
from score_math import map_recall, audit
from followup_stats import analyze
from scaled_math import timing_gate


def full_costs(a, key, dimension, main, local, flat, wide):
    large = a.receipt(H/'wide-evaluation-v2'/key)
    oldfine = a.receipt(H/'hierarchy-wide-extension-evaluation-v2'/key/'fine263long')
    name = key.rsplit('-', 1)[0]
    global_source = a.receipt(H/'wide-source-v2'/name)
    original_source = a.receipt(H/'large-source-search-v1'/name)
    parent = large['global_checks']['large_flat263long']['extra_projection_seconds']
    first = oldfine['projection_seconds']; second = local['sum_placement_call_seconds']
    extra = dict(fine16=first, fine64_route_only=first, fine64_refit=second,
                 policy16=parent+first, policy64=parent+second, policy_three=parent+first+second,
                 flat413=wide['flat_checks']['projection_seconds'], flat563=flat['projection_seconds'])
    costs = copy.deepcopy(main['full_recipe_costs'])
    for label, cost in costs.items():
        original = cost['recorded_full_panel_placement_seconds']
        cost.update(reference_coordinate_route_bytes=NREF*(dimension*4*cost['reference_coordinate_levels']+cost['route_bytes_per_reference']),
                    original_prefix_and_query_placement_seconds=original,
                    extra_reference_placement_seconds=extra[label],
                    recorded_full_panel_placement_seconds=original+extra[label],
                    additional_local_source_window_call_seconds_nonadditive=local['source_seconds'] if label in ['fine64_refit','policy64','policy_three'] else None,
                    shared_original_global_source_stage_seconds_nonadditive=original_source['seconds'],
                    shared_extra_global_source_stage_seconds_nonadditive=global_source['seconds'],
                    additional_local_stage_wall_seconds_nonadditive=local['seconds'] if label in ['fine64_refit','policy64','policy_three'] else None,
                    scope='Full inherited recipe, fixed fits counted once, original prefix/query placement plus extra-reference calls. Shared-host call sums are observations, not isolated end-to-end deployment forecasts. Streaming source wall overlaps CPU placement and is nonadditive. All unknown original search/index/metadata costs remain unknown. Coordinate payload excludes source/index/common-ID/metadata/view-directory costs.')
    return costs


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic(); a = Inputs(); key = f'{name}-{dimension}d'; root = out/key; root.mkdir()
    mainroot = H/'depth-resolution-evaluation-v1'/key; main = a.receipt(mainroot)
    localroot = H/(PREFIX+'local-v1')/key; local = a.receipt(localroot)
    flatroot = H/(PREFIX+'flat-v1')/key; flat = a.receipt(flatroot)
    wideroot = H/'hierarchy-wide-extension-evaluation-v2'/key; wide = a.receipt(wideroot)
    fine16root = wideroot/'fine263long'; fine16record = a.receipt(fine16root)
    source = H/'wide-source-v2'/name; sr = a.receipt(source)
    truth = [a.array(source, f, sr) for f in TRUTH]
    oldsource = H/'source-search-v1'/name; osr = a.receipt(oldsource)
    oldtruth = [a.array(oldsource, f, osr) for f in TRUTH]
    points16 = a.array(fine16root, 'per-view-raw.f32.npy', fine16record)
    route16 = a.array(fine16root, 'route.u8.npy', fine16record)
    points64 = a.array(localroot, 'per-view64-raw.f32.npy', local)
    route64 = a.array(localroot, 'route64.u8.npy', local)
    np.testing.assert_array_equal(route64//4, route16)
    scores, coverages, geometry, replaychecks = {}, {}, {}, {}
    for label, points, route in [('fine16', points16, route16), ('fine64_route_only', points16, route64), ('fine64_refit', points64, route64)]:
        guard(); scores[label], coverages[label], geometry[label] = routed_scores(points, route, truth)
        prefix = np.r_[points[:OLD], points[NREF:]]; oldroute = np.r_[route[:OLD], route[NREF:]]
        replay, _, check = routed_scores(prefix, oldroute, oldtruth, nref=OLD, budgets=BUDGETS[:4])
        np.testing.assert_array_equal(replay, a.array(mainroot, label+'-recall.f64.npy', main))
        replaychecks[label] = dict(all_original_query_scores_bitexact=True, witnesses=check)
    np.testing.assert_array_equal(scores['fine16'][:, :2], a.array(fine16root, 'fine-recall.f64.npy', fine16record))
    np.testing.assert_array_equal(coverages['fine16'], a.array(fine16root, 'source-route-coverage.f64.npy', fine16record))
    np.testing.assert_array_equal(coverages['fine64_route_only'], coverages['fine64_refit'])
    assert np.all(coverages['fine64_refit'] <= coverages['fine16']+1e-13)
    flatpoints = a.array(flatroot, 'flat563-projected.f32.npy', flat)
    scores['flat563'], ties = map_recall(flatpoints[:NREF], flatpoints[NREF:], *truth, workers=2, budgets=BUDGETS)
    geometry['flat563'] = audit(flatpoints[:NREF], flatpoints[NREF:], *truth, scores['flat563'], count=32, budgets=BUDGETS)
    replay, _ = map_recall(flatpoints[:OLD], flatpoints[NREF:], *oldtruth, workers=2, budgets=BUDGETS[:4])
    np.testing.assert_array_equal(replay, a.array(mainroot, 'flat563-recall.f64.npy', main))
    replaychecks['flat563'] = dict(all_original_query_scores_bitexact=True)
    parent = a.array(wideroot, 'flat263_long-recall.f64.npy', wide)
    scores['flat413'] = a.array(wideroot, 'flat413_long-recall.f64.npy', wide)
    scores['policy16'] = np.column_stack([scores['fine16'][:, 0], parent[:, 1:]])
    np.testing.assert_array_equal(scores['policy16'], a.array(wideroot, 'backbone_fine15-recall.f64.npy', wide))
    scores['policy64'] = np.column_stack([scores['fine64_refit'][:, 0], parent[:, 1:]])
    scores['policy_three'] = np.column_stack([scores['fine64_refit'][:, 0], scores['fine16'][:, 1], parent[:, 2:]])
    delta = contrasts(scores); assert delta.shape == (Q, 40)
    np.testing.assert_allclose((scores['fine64_route_only']-scores['fine16'])+(scores['fine64_refit']-scores['fine64_route_only']),
                               scores['fine64_refit']-scores['fine16'], atol=1e-15, rtol=0)
    for label, value in scores.items():np.save(root/(label+'-recall.f64.npy'), value)
    for f, value in [('query-delta.f64.npy', delta), ('source-coverage16.f64.npy', coverages['fine16']), ('source-coverage64.f64.npy', coverages['fine64_refit'])]:np.save(root/f, value)
    inference = analyze(name, key, delta, columns(), SEED, root)
    for j, c in enumerate(inference['contrasts']):
        c['loss_fraction'] = float(np.mean(delta[:, j] < -1e-13)); c['gain_fraction'] = float(np.mean(delta[:, j] > 1e-13))
    transitions = {}
    for label in ['policy16','policy64','policy_three']:
        change = np.diff(scores[label], axis=1)
        transitions[label] = [dict(from_budget=x, to_budget=y, mean_delta=float(change[:, j].mean()),
            loss_fraction=float(np.mean(change[:, j] < -1e-13)), quantiles=np.quantile(change[:, j], [0,.05,.5,.95,1]).tolist())
            for j, (x,y) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))]
    costs = full_costs(a, key, dimension, main, local, flat, wide)
    record = dict(status='complete', utc=now(), name=name, dimension=dimension, seconds=time.monotonic()-tick,
                  references=NREF, queries=Q, budgets=BUDGETS, inference=inference, full_recipe_costs=costs,
                  score_means={label:value.mean(0).tolist() for label,value in scores.items()},
                  source_coverage_means={label:float(value.mean()) for label,value in coverages.items()},
                  transitions=transitions, original_prefix_score_replays=replaychecks,
                  original_fine16_wide_scores_bitexact=True, fine64_coverage_never_exceeds_fine16=True,
                  flat_ties=ties, geometry_witnesses=geometry, new_fits=0, fresh_query_access=False,
                  main_query_motion_receipt_sha256=sha(mainroot/'complete.json'), query_motion_unchanged=True,
                  bindings=a.bindings, files={p.name:sha(p) for p in root.glob('*.npy')},
                  scope='All frozen wide comparisons, original40-contrast case families, exposed development queries. Candidate population and source truth change together. Fixed query coordinates mean query motion equals the main study. No selection, fresh confirmation or full-corpus claim.')
    write(root/'complete.json', record); bytes_guard()
    return dict(name=name, dimension=dimension, seconds=record['seconds'], receipt_sha256=sha(root/'complete.json'))


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/(PREFIX+'intent-v1.json'));write(out/'intent.json',intent);a=Inputs()
    assert intent['contrasts']==columns()
    for name in [PREFIX+'local-v1',PREFIX+'flat-v1','depth-resolution-audit-v1']:completed(a,name)
    cases=[(n,d) for n in intent['panels'] for d in intent['dimensions']]
    records=[one(*cases[0],str(out))]
    gate=timing_gate(records[0]['seconds'],sum(d/2 for _,d in cases[1:]),2,2700)
    write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate))
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,n,d,str(out)) for n,d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result());write(out/'progress.json',dict(status='depth_wide_evaluation',utc=now(),complete=len(records),total=8))
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=records,specified_contrasts=320,
                                  first_case_timing_gate=gate,stage_bindings=a.bindings,artifact_bytes=bytes_guard(),fresh_query_access=False))


if __name__=='__main__':run()
