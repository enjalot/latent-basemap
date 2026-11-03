"""Inventory only completed 1M-reference maps corresponding to main recipes."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from common import H, read, write, sha, now, guard
from fresh_validation_catalog import Catalog, CORE
from fresh_validation_math import key, recipe_digest, REGISTRY_SHA
from fresh_wide_math import BUDGETS, NREF, NQ, OLD


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); c = Catalog()
    ip = H/intent_name; c.bind(ip); intent = read(ip)
    assert intent['status'] == 'wide_catalog_preparation_not_nomination'
    write(out/'intent.json', intent)
    descriptor = intent['main_catalog']; path = Path(descriptor['path'])
    assert c.completed(path.parent.name); c.bind(path, descriptor['sha256']); main = read(path)
    for p, digest in main['bindings'].items(): c.bind(p, digest)
    for descriptor in intent['audits']:
        c.bind(descriptor['path'], descriptor['sha256']); assert read(descriptor['path'])['status'] in ['complete', 'passed']
    available = {key(r): r for r in main['recipes']}; recipes = []
    for k in intent['recipe_keys']:
        guard(); r = available[k]; name, d, label = r['name'], r['dimension'], r['label']; case = f'{name}-{d}d'
        assert name in CORE
        if r.get('composition'):
            from fresh_static_composition import METHOD
            comp = r['composition']; alpha = comp['local_fraction']
            assert r['kind'] == 'static' and comp['method'] == METHOD and alpha in [.25, .5, .75, 1.]
            assert label == 'backbone_blend_local'+str(round(alpha*100))
            assert c.completed('backbone-wide-blend-audit-v1')
            source_label = 'local_fraction'+format(alpha, 'g')
            stage, pointsfile, scorefile = 'backbone-wide-blend-evaluation-v1', source_label+'-projected.f32.npy', source_label+'-recall.f64.npy'
        elif label in ['small_whole250', 'large_coarse200', 'large_flat263long']:
            stage, pointsfile, scorefile = 'wide-evaluation-v2', label+'-projected.f32.npy', label+'-recall.f64.npy'
        elif label in ['million200', 'large800']:
            stage, pointsfile, scorefile = 'million-support-evaluation-v2', label+'-projected.f32.npy', 'current1M-'+label+'-recall.f64.npy'
        elif label == 'large_flat413long':
            stage, pointsfile, scorefile = 'hierarchy-wide-extension-evaluation-v2', 'flat413_long-projected.f32.npy', 'flat413_long-recall.f64.npy'
        else:
            assert label in ['mature_fine15', 'long_local_fine15', 'backbone_fine15']
            stage = 'scaled-wide-evaluation-v2' if label == 'mature_fine15' else 'hierarchy-wide-extension-evaluation-v2'
            part = {'mature_fine15': 'parent200_local33', 'long_local_fine15': 'fine200long', 'backbone_fine15': 'fine263long'}[label]
            pointsfile, scorefile = 'per-view-raw.f32.npy', 'fine-recall.f64.npy'
        assert c.completed(stage)
        root = H/stage/case
        if r['kind'] == 'fine_parent_policy': root = root/part
        cr = c.receipt(root)
        points = c.array(root, pointsfile, [NREF+NQ, d])
        old = np.load(r['reference_and_development_coordinates']['path'], mmap_mode='r')
        c.bind(r['reference_and_development_coordinates']['path'], r['reference_and_development_coordinates']['sha256'])
        full = np.load(points['path'], mmap_mode='r'); start = r['development_query_slice'][0]
        np.testing.assert_array_equal(full[:OLD], old[:OLD]); np.testing.assert_array_equal(full[NREF:], old[start:start+NQ])
        descriptor = {'recipe_key': k, 'main_recipe_sha256': recipe_digest(r), 'name': name, 'dimension': d,
            'label': label, 'kind': r['kind'], 'reference_slice': [0, NREF], 'development_query_slice': [NREF, NREF+NQ],
            'reference_and_development_coordinates': points, 'budgets': BUDGETS,
            'old_main_reference_prefix_and_queries_bitexact': True}
        if r['kind'] == 'static':
            descriptor['development_scores'] = c.array(root, scorefile, [NQ, 5])
        else:
            route_root = H/'scaled-wide-source-v1'/case/part if label == 'mature_fine15' else root
            descriptor['reference_and_development_route'] = c.array(route_root, 'route.u8.npy', [NREF+NQ])
            route = np.load(descriptor['reference_and_development_route']['path'])
            oldroute = np.load(r['reference_and_development_route']['path']); c.bind(r['reference_and_development_route']['path'], r['reference_and_development_route']['sha256'])
            np.testing.assert_array_equal(route[:OLD], oldroute[:OLD]); np.testing.assert_array_equal(route[NREF:], oldroute[OLD:])
            descriptor['development_fine_scores'] = c.array(root, scorefile, [NQ, 2])
            descriptor['broad_level'] = r['broad_level']
            descriptor['policy'] = {**r['policy'], '64000': r['broad_level']}
        recipes.append(descriptor)
    assert len(recipes) == len({r['recipe_key'] for r in recipes})
    populations = []
    assert c.completed('wide-roles-v2') and c.completed('wide-source-v2')
    for name in sorted({r['name'] for r in recipes}):
        p = next(p for p in main['populations'] if p['name'] == name); root = H/'wide-roles-v2'/name
        rr = c.receipt(root); source = c.receipt(H/'wide-source-v2'/name)
        assert source['extra_role_receipt_sha256'] == c.bind(root/'complete.json')
        assert rr['original_role_receipt_sha256'] == c.bind(H/'evaluation-panels-v1'/name/'complete.json')
        width = p['reference_vectors']['shape'][1]
        populations.append({'name': name, 'references': NREF, 'reference_vectors': p['reference_vectors'],
            'extra_reference_vectors': c.array(root, 'extra-vectors.f32.npy', [NREF-OLD, width]),
            'qualified_development_truth_receipt_sha256': c.bind(H/'wide-source-v2'/name/'complete.json')})
    result = {'status': 'prepared_wide_catalog_not_opening_contract', 'utc': now(), 'main_catalog': intent['main_catalog'],
        'reserved_registry_sha256': c.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA),
        'recipes': recipes, 'populations': populations, 'bindings': c.bindings,
        'scope': 'Same fixed fits/routes/query placements as main recipes; only reference population/source15truth expand. Inventory is not validation nomination.'}
    write(out/'catalog.json', result)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'catalog_sha256': sha(out/'catalog.json'), 'available_recipes': len(recipes), 'verified_bindings': len(c.bindings),
        'fresh_vectors_source_truth_or_quality_opened': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); run(p.parse_args().intent_name)
