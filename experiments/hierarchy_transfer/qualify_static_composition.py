"""Check composite placement arithmetic using completed training maps only."""
import copy
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit
from fresh_validation_math import key, recipe_digest
from fresh_static_composition import METHOD, ALPHAS, compose, dependencies, ordered_recipes, validate_recipes, fixture


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.stage('backbone-hierarchy-maps-v1'); a.stage('backbone-hierarchy-parents-v1')
    catalog_root, summary = a.stage('fresh-validation-catalog-v4')
    a.bind(catalog_root/'catalog.json', summary['catalog_sha256']); recipes = read(catalog_root/'catalog.json')['recipes']
    baseline_order = sorted(recipes, key=lambda r: r['kind'] != 'static')
    assert [key(r) for r in ordered_recipes(recipes)] == [key(r) for r in baseline_order]
    validate_recipes(recipes, a.bind)
    parent = next(r for r in recipes if key(r) == 'monet-clip512-2d/large_coarse200')
    local = next(r for r in recipes if key(r) == 'monet-clip512-2d/mature_fine15')
    path = Path(local['windows'][0]['raw_coordinates']['receipt_path']); a.bind(path); fit = read(path)
    synthetic = {'name': parent['name'], 'dimension': 2, 'label': '__preflight_only', 'kind': 'static',
        'support_prefix_rows': 262144, 'reference_rows': 262144, 'training_row_epochs': fit['total_row_epochs'],
        'composition': {'method': METHOD, 'local_fraction': .25,
            'parent_recipe_key': key(parent), 'parent_recipe_sha256': recipe_digest(parent),
            'local_recipe_key': key(local), 'local_recipe_sha256': recipe_digest(local),
            'alignment_receipt': {'path': str(path), 'sha256': sha(path)}, 'alignments': [x['alignment'] for x in fit['fits']]}}
    validate_recipes([synthetic]+recipes, a.bind)
    sequence = [key(r) for r in ordered_recipes([synthetic]+recipes)]
    assert sequence.index(key(parent)) < sequence.index(key(local)) < sequence.index(key(synthetic))
    negative = []
    for name in ['missing_parent', 'changed_parent_descriptor', 'unregistered_weight', 'changed_training_alignment']:
        s, base = copy.deepcopy(synthetic), copy.deepcopy(recipes)
        if name == 'missing_parent': base = [r for r in base if key(r) != key(parent)]
        elif name == 'changed_parent_descriptor': s['composition']['parent_recipe_sha256'] = '0'*64
        elif name == 'unregistered_weight': s['composition']['local_fraction'] = .4
        else: s['composition']['alignments'][0]['offset'][0] += 1
        try: validate_recipes([s]+base, a.bind)
        except AssertionError: negative.append({'case': name, 'rejected': True})
        else: raise AssertionError(name+' was accepted')
    cycle_a = {'name': 'fixture', 'dimension': 2, 'label': 'a', 'kind': 'static',
               'composition': {'parent_recipe_key': 'fixture-2d/b', 'local_recipe_key': 'fixture-2d/b'}}
    cycle_b = {'name': 'fixture', 'dimension': 2, 'label': 'b', 'kind': 'static',
               'composition': {'parent_recipe_key': 'fixture-2d/a', 'local_recipe_key': 'fixture-2d/a'}}
    try: ordered_recipes([cycle_a, cycle_b])
    except AssertionError: negative.append({'case': 'cyclic_dependencies', 'rejected': True})
    else: raise AssertionError('cycle was accepted')
    from fresh_wide_math import validate_opening
    w = SimpleNamespace(recipes=[{'name': 'openalex', 'dimension': 2, 'label': 'million200', 'support_prefix_rows': 1048576}])
    try: validate_opening(w, {'wide_reference_comparison': {'recipe_keys': ['openalex-2d/large_coarse200']}})
    except AssertionError as e:
        assert 'Every nominated1M-support recipe' in str(e)
        negative.append({'case': 'wide_companion_omits_nominated_million_recipe', 'rejected': True})
    else: raise AssertionError('Missing million descriptor was accepted')
    write(out/'fixture.json', fixture()); write(out/'negative-checks.json', negative)
    intent = read(H/'backbone-hierarchy-intent-v1.json'); a.bind(H/'backbone-hierarchy-intent-v1.json')
    records, windows, rows = [], 0, 0
    for name in intent['panels']:
        for d in [2, 3]:
            guard(); case = f'{name}-{d}d'; parent_root = H/'backbone-hierarchy-parents-v1'/case
            training_parent = a.array(parent_root, 'parent263.f32.npy')
            fits = H/'backbone-hierarchy-maps-v1'/case/'parent263_local100'; record = a.receipt(fits)
            transforms = [x['alignment'] for x in record['fits']]
            maximum = 0.; replayed = 0
            for window, transform in enumerate(transforms):
                raw = a.array(fits, f'w{window:02d}-raw.f32.npy')
                ids = a.array(parent_root/'parent263_local100', f'window{window:02d}-ids.i32.npy')
                parent_points = training_parent[ids]; route = np.full(len(raw), window, np.uint8)
                chosen = np.unique(np.linspace(0, len(raw)-1, 16).astype(np.int32))
                aligned = transform['scale']*raw.astype(np.float64)@np.asarray(transform['rotation'])+np.asarray(transform['offset'])
                np.testing.assert_array_equal(compose(parent_points, raw, route, transforms, 0), parent_points)
                for alpha in ALPHAS:
                    full = compose(parent_points, raw, route, transforms, alpha)
                    expected = np.asarray((1-alpha)*parent_points.astype(np.float64)+alpha*aligned, np.float32)
                    np.testing.assert_array_equal(full, expected)
                    selected = compose(parent_points[chosen], raw[chosen], route[chosen], transforms, alpha)
                    np.testing.assert_array_equal(selected, full[chosen])
                    # Independent scalar arithmetic, allowing only storage ULPs.
                    for i, row in enumerate(chosen):
                        for axis in range(d):
                            moved = math.fsum(float(raw[row, k])*transform['rotation'][k][axis] for k in range(d))*transform['scale']+transform['offset'][axis]
                            exact = np.float32((1-alpha)*float(parent_points[row, axis])+alpha*moved)
                            error = abs(float(exact)-float(selected[i, axis]))
                            limit = 2*abs(float(np.spacing(exact)))+64*np.finfo(float).eps*max(1, abs(moved))
                            assert error <= limit
                            maximum = max(maximum, error)
                    replayed += len(chosen)
                windows += 1; rows += len(raw)
            records.append({'name': name, 'dimension': d, 'windows': 16, 'all_training_rows_development_formula_bitexact': True,
                'query_sized_batches_bitexact': True, 'sampled_rows_across_four_fractions': replayed,
                'maximum_independent_scalar_coordinate_error': maximum})
            write(out/'progress.json', {'status': 'training_only_composition_checks', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'checks.json', records); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': len(records), 'windows': windows, 'training_rows': rows, 'local_fractions': ALPHAS,
        'existing128_placement_order_unchanged': True, 'dependency_order_checks_passed': True, 'negative_checks': len(negative),
        'formula_and_query_sized_batch_replay_bitexact': True, 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'files': {f: sha(out/f) for f in ['checks.json', 'fixture.json', 'negative-checks.json']},
        'fresh_roles_closed': True, 'partial_scientific_quality_opened': False,
        'scope': 'Training-coordinate arithmetic and dependency guards only. No development quality, recipe nomination or reserved query access. Every actual composite still needs its completed descriptor and old-query source/placement/composition/score replay.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
