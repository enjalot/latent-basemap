"""Hold old source truth fixed to separate candidate expansion from truth change."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from audit_validation_preparation import Audit
from static_blend_competition import ARMS, BUDGETS, inputs as old_inputs
from route_loss_decomposition import axes
from score_math import map_recall
from scaled_math import timing_gate
from report_metric import export

OLD, WIDE, NQ = 262144, 1048576, 2048
PREFIX = 'blend-population-decomposition-'
FIELDS = ['old_population_old_truth', 'wide_population_old_truth', 'wide_population_new_truth',
          'candidate_expansion_component', 'truth_change_component', 'total_population_change']
TRUTH_FIELDS = ['old_truth_own_route_mass', 'new_truth_own_route_mass',
                'new_truth_mass_in_old_prefix', 'old_new_shared_truth_mass']


def components(old, fixed, current):
    result = np.stack([old, fixed, current, fixed-old, current-fixed, current-old], axis=-1)
    np.testing.assert_allclose(result[..., 3]+result[..., 4], result[..., 5], atol=2e-13, rtol=0)
    assert np.max(result[..., 3]) <= 2e-13, 'adding candidates cannot improve fixed-truth recall'
    return result


def truth_descriptors(old_truth, new_truth, route, nref):
    result = []
    for q in range(len(old_truth[0])-1):
        def weighted(truth):
            ptr, ids, mass = truth; lo, hi = ptr[q:q+2]
            assert abs(math.fsum(mass[lo:hi])-15) < 2e-11
            assert len(set(map(int, ids[lo:hi]))) == hi-lo
            return dict(zip(map(int, ids[lo:hi]), map(float, mass[lo:hi])))
        old, new = weighted(old_truth), weighted(new_truth); owner = route[nref+q]
        result.append([math.fsum(w for i, w in old.items() if route[i] == owner)/15,
            math.fsum(w for i, w in new.items() if route[i] == owner)/15,
            math.fsum(w for i, w in new.items() if i < OLD)/15,
            math.fsum(min(w, new.get(i, 0.)) for i, w in old.items())/15])
    return np.asarray(result)


def wide_inputs(a, name, d, arm):
    case = f'{name}-{d}d'; root = H/'backbone-wide-blend-evaluation-v1'/case
    coordinate_root = H/'hierarchy-wide-extension-evaluation-v2'/case if arm in ARMS[:2] else root
    filename = arm+'-projected.f32.npy'
    points = a.array(coordinate_root, filename)
    scores = a.array(root, arm+'-recall.f64.npy')[:, :4]
    route_root = H/'hierarchy-wide-extension-evaluation-v2'/case/'fine263long'
    route = a.array(route_root, 'route.u8.npy')
    truthroot = H/'wide-source-v2'/name
    truth = [a.array(truthroot, f) for f in
             ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    desc = {'coordinates': {'path': str(coordinate_root/filename), 'sha256': a.bind(coordinate_root/filename)},
            'scores': {'path': str(root/(arm+'-recall.f64.npy')), 'sha256': a.bind(root/(arm+'-recall.f64.npy'))},
            'route': {'path': str(route_root/'route.u8.npy'), 'sha256': a.bind(route_root/'route.u8.npy')}}
    assert points.shape == (WIDE+NQ, d) and scores.shape == (NQ, 4)
    return points, route, scores, truth, desc


def bytes_guard():
    guard(); seen = set(); size = 0
    for root in H.glob(PREFIX+'*'):
        if root.is_dir():
            for p in root.rglob('*'):
                if p.is_file():
                    s = p.stat(); identity = (s.st_dev, s.st_ino)
                    if identity not in seen: seen.add(identity); size += s.st_blocks*512
    assert size < .25*2**30, 'population decomposition250MiB artifact cap'
    return size


def summarize(values, mask, j):
    return {'queries': int(mask.sum()), **{f+'_pp': 100*float(values[mask, j, k].mean())
                                         for k, f in enumerate(FIELDS)}}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/intent_name); intent = read(H/intent_name); write(out/'intent.json', intent)
    assert intent['status'] == 'registered_post_result_descriptive_diagnostic'
    assert intent['arms'] == ARMS and intent['budgets'] == BUDGETS and intent['fields'] == FIELDS
    for dep in intent['dependencies']:
        a.stage(dep['stage']); a.bind(H/dep['stage']/'summary.json', dep['summary_sha256'])
    records, cases_out, cohorts_out, effect_rows, effect_groups, truth_rows = [], [], [], [], [], []
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    for number, (name, d) in enumerate(cases):
        start = time.monotonic(); case = f'{name}-{d}d'; values_by_arm = {}; labels = axes(a, name, d)
        masks = [(None, None, np.ones(NQ, bool))]+[(axis, str(g), np.asarray(v) == g)
            for axis, v in labels.items() for g in np.unique(v)]
        for arm in ARMS:
            bytes_guard(); oldpoints, oldroute, oldscores, oldtruth, olddesc = old_inputs(a, name, d, arm)
            points, route, current, truth, desc = wide_inputs(a, name, d, arm)
            np.testing.assert_array_equal(points[:OLD], oldpoints[:OLD])
            np.testing.assert_array_equal(points[WIDE:], oldpoints[OLD:])
            np.testing.assert_array_equal(route[:OLD], oldroute[:OLD])
            np.testing.assert_array_equal(route[WIDE:], oldroute[OLD:])
            assert np.all(oldtruth[1] < OLD)
            fixed, ties = map_recall(points[:WIDE], points[WIDE:], *oldtruth, workers=2, budgets=BUDGETS)
            values = components(oldscores, fixed, current); values_by_arm[arm] = values
            folder = out/case/arm; folder.mkdir(parents=True)
            np.save(folder/'components.f64.npy', values)
            write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                'arm': arm, 'fields': FIELDS, 'budgets': BUDGETS, 'old_descriptors': olddesc,
                'wide_descriptors': desc, 'fixed_truth_map_ties': ties,
                'old_prefix_query_and_route_bitexact': True, 'files': {'components.f64.npy': sha(folder/'components.f64.npy')}})
            records.append({'folder': str(folder), 'receipt_sha256': sha(folder/'complete.json')})
            for axis, group, mask in masks:
                for j, b in enumerate(BUDGETS):
                    row = {'representation': name, 'dimension': d, 'arm': arm, 'budget': b, **summarize(values, mask, j)}
                    if axis is None: cases_out.append(row)
                    else: cohorts_out.append({**row, 'axis': axis, 'group': group, 'eligible': int(mask.sum()) >= 40})
            if arm == ARMS[0]:
                descriptor_values = truth_descriptors(oldtruth, truth, route, WIDE)
                np.save(out/case/'truth-descriptors.f64.npy', descriptor_values)
                for axis, group, mask in masks:
                    truth_rows.append({'representation': name, 'dimension': d, 'axis': axis or 'all', 'group': group or 'all',
                        'queries': int(mask.sum()), 'eligible': int(mask.sum()) >= 40,
                        **{f+'_percent': 100*float(descriptor_values[mask, j].mean()) for j, f in enumerate(TRUTH_FIELDS)}})
        for candidate in ARMS[2:]:
            for control in ARMS[:2]:
                effect = values_by_arm[candidate]-values_by_arm[control]
                np.testing.assert_allclose(effect[..., 3]+effect[..., 4], effect[..., 5], atol=2e-13, rtol=0)
                for axis, group, mask in masks:
                    for j, b in enumerate(BUDGETS):
                        row = {'representation': name, 'dimension': d, 'candidate': candidate, 'control': control,
                            'budget': b, **summarize(effect, mask, j)}
                        if axis is None: effect_rows.append(row)
                        else: effect_groups.append({**row, 'axis': axis, 'group': group, 'eligible': int(mask.sum()) >= 40})
        if number == 0:
            gate = timing_gate(time.monotonic()-start, sum(dim/2 for _, dim in cases[1:]), 1, 14400)
            write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
        write(out/'progress.json', {'status': 'fixed_old_truth_decomposition', 'utc': now(), 'complete': number+1, 'total': len(cases)})
    assert len(records) == 48 and len(cases_out) == 192 and len(effect_rows) == 256
    for filename, rows in [('all-case-components.csv', cases_out), ('all-cohort-components.csv', cohorts_out),
        ('all-case-effect-components.csv', effect_rows), ('all-cohort-effect-components.csv', effect_groups),
        ('truth-population-descriptors.csv', truth_rows)]: export(out/filename, rows)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'map_cases': len(records), 'case_rows': len(cases_out), 'cohort_rows': len(cohorts_out),
        'effect_rows': len(effect_rows), 'cohort_effect_rows': len(effect_groups), 'records': records,
        'fields': FIELDS, 'truth_fields': TRUTH_FIELDS, 'first_case_timing_gate': gate,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and (p.suffix == '.csv' or p.name == 'truth-descriptors.f64.npy')},
        'artifact_bytes': bytes_guard(), 'new_fits_or_placement_calls': 0, 'fresh_roles_closed': True,
        'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name'); parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.preflight:
            from audit_blend_population_decomposition import fixtures
            print(fixtures())
        else: run(args.intent_name)
