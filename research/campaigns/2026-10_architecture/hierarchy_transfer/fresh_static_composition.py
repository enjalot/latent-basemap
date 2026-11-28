"""Query-only composition of fixed static maps from qualified placements.

The output is a static map. Its placement depends on both a global fit and a
raw local fit; these dependencies and their exact descriptors stay explicit.
"""
from pathlib import Path
import numpy as np
from common import read, sha

METHOD = 'training_similarity_then_fixed_local_blend_v1'
ALPHAS = [.25, .5, .75, 1.]


def recipe_key(r): return f"{r['name']}-{r['dimension']}d/{r['label']}"


def dependencies(recipe):
    if recipe.get('composition'):
        c = recipe['composition']; return [c['parent_recipe_key'], c['local_recipe_key']]
    if recipe['kind'] == 'fine_parent_policy':
        return sorted({f"{recipe['name']}-{recipe['dimension']}d/{level}"
                       for level in recipe['policy'].values() if level != 'exclusive_fine'})
    assert recipe['kind'] == 'static'; return []


def ordered_recipes(recipes):
    # With no composites this preserves the existing stable static/fine order.
    pending = sorted(recipes, key=lambda r: r['kind'] != 'static')
    available = {recipe_key(r) for r in recipes}; assert len(available) == len(recipes)
    for r in recipes: assert set(dependencies(r)) <= available, 'Missing placement dependency'
    ordered, seen = [], set()
    while pending:
        progressed = False
        for recipe in pending[:]:
            if set(dependencies(recipe)) <= seen:
                ordered.append(recipe); seen.add(recipe_key(recipe)); pending.remove(recipe); progressed = True
        assert progressed, 'Cyclic placement dependencies'
    return ordered


def validate_recipes(recipes, bind):
    from fresh_validation_math import recipe_digest
    available = {recipe_key(r): r for r in recipes}
    ordered_recipes(recipes)
    for recipe in recipes:
        if not recipe.get('composition'): continue
        c = recipe['composition']
        assert recipe['kind'] == 'static' and c['method'] == METHOD and c['local_fraction'] in ALPHAS
        assert recipe['support_prefix_rows'] == recipe['reference_rows'] == 262144
        parent, local = [available[c[k+'_recipe_key']] for k in ['parent', 'local']]
        assert parent['kind'] == 'static' and not parent.get('composition')
        assert local['kind'] == 'fine_parent_policy'
        for dependency, role in [(parent, 'parent'), (local, 'local')]:
            assert dependency['name'] == recipe['name'] and dependency['dimension'] == recipe['dimension']
            assert dependency['reference_rows'] == recipe['reference_rows']
            assert dependency['support_prefix_rows'] == recipe['support_prefix_rows']
            assert recipe_digest(dependency) == c[role+'_recipe_sha256'], 'Changed composition dependency'
        assert local['broad_level'] == parent['label']
        descriptor = c['alignment_receipt']; bind(descriptor['path'], descriptor['sha256']); fit = read(descriptor['path'])
        assert fit['status'] == 'complete' and len(fit['fits']) == 16
        assert recipe['training_row_epochs'] == fit['total_row_epochs']
        assert len(c['alignments']) == 16
        for w, transform in enumerate(c['alignments']):
            assert transform == fit['fits'][w]['alignment'], 'Only the recorded training alignment is allowed'
            rotation, offset = np.asarray(transform['rotation']), np.asarray(transform['offset'])
            assert rotation.shape == (recipe['dimension'], recipe['dimension']) and offset.shape == (recipe['dimension'],)
            assert np.isfinite(rotation).all() and np.isfinite(offset).all() and np.isfinite(transform['scale'])


def compose(parent, raw, route, alignments, alpha):
    parent = np.asarray(parent, np.float32); raw = np.asarray(raw, np.float32); route = np.asarray(route)
    assert parent.shape == raw.shape and parent.ndim == 2 and len(route) == len(raw)
    assert alpha in [0.]+ALPHAS and len(alignments) == 16
    assert np.all((route >= 0) & (route < 16))
    aligned = np.empty(raw.shape, np.float64); seen = np.zeros(len(raw), np.uint8)
    for number, transform in enumerate(alignments):
        selected = np.flatnonzero(route == number)
        if not len(selected): continue
        # Match the completed development arithmetic, including multiplication
        # before the small matrix product and the final storage rounding.
        aligned[selected] = transform['scale']*raw[selected].astype(np.float64)@np.asarray(transform['rotation'])+np.asarray(transform['offset'])
        seen[selected] += 1
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    assert np.isfinite(aligned).all() and np.isfinite(parent).all()
    points = np.asarray((1-alpha)*parent.astype(np.float64)+alpha*aligned, np.float32)
    return points


def query_coordinates(w, recipe, evaluation):
    c = recipe['composition']; case = f"{recipe['name']}-{recipe['dimension']}d"
    parent_root = Path(evaluation)/c['parent_recipe_key']; local_root = Path(evaluation)/c['local_recipe_key']
    parent_record, local_record = w.receipt(parent_root), w.receipt(local_root)
    assert parent_record['recipe_key'] == c['parent_recipe_key'] and local_record['recipe_key'] == c['local_recipe_key']
    assert parent_record['source_receipt_sha256'] == local_record['source_receipt_sha256']
    points = compose(w.local_array(parent_root, 'query-coordinates.f32.npy'),
        w.local_array(local_root, 'query-coordinates.f32.npy'), w.local_array(local_root, 'route.u8.npy'),
        c['alignments'], c['local_fraction'])
    return points, {'method': METHOD, 'local_fraction': c['local_fraction'],
        'parent_receipt_sha256': w.bind(parent_root/'complete.json'),
        'local_receipt_sha256': w.bind(local_root/'complete.json'),
        'composition_code_sha256': w.bind(Path(__file__)),
        'reused_dependency_placement_seconds': parent_record['placement_seconds']+local_record['placement_seconds'],
        'additional_placement_calls': 0, 'scored_storage_dtype': 'float32'}


def fixture():
    parent = np.arange(64, dtype=np.float32).reshape(32, 2)
    raw = parent+4; route = np.repeat(np.arange(16), 2)
    alignments = [{'scale': 2., 'rotation': [[0., -1.], [1., 0.]], 'offset': [3., 5.]} for _ in range(16)]
    expected_aligned = np.column_stack([2*raw[:, 1]+3, -2*raw[:, 0]+5])
    np.testing.assert_array_equal(compose(parent, raw, route, alignments, 0.), parent)
    for alpha in ALPHAS:
        np.testing.assert_array_equal(compose(parent, raw, route, alignments, alpha),
            np.asarray((1-alpha)*parent+alpha*expected_aligned, np.float32))
    return {'status': 'passed', 'raw_frame_then_similarity_then_blend': True,
            'local_fraction_and_zero_endpoint': True, 'all_16_routes': True}
