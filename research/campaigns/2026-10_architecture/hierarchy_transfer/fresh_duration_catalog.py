"""Add completed local100 recipes without changing existing descriptors."""
import copy
import os
from pathlib import Path
import time
from common import H, guard, read, write, sha, now
from fresh_validation_catalog import Catalog, CORE
from fresh_validation_math import key, recipe_digest, REGISTRY_SHA
from support_dose_factorial_math import exclusion_check

def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); c = Catalog()
    base = H/'fresh-validation-catalog-v2'; assert c.completed(base.name)
    summary = read(base/'summary.json'); c.bind(base/'catalog.json', summary['catalog_sha256'])
    old = read(base/'catalog.json'); assert not old['pending'] and len(old['recipes']) == 64
    for p, digest in old['bindings'].items(): c.bind(p, digest)
    for stage in ['hierarchy-duration-maps-v1', 'hierarchy-duration-evaluation-v1', 'hierarchy-duration-audit-v1',
                  'long-local-transfer-maps-v1', 'long-local-transfer-evaluation-v1', 'long-local-transfer-audit-v1']:
        assert c.completed(stage), 'Only wholly complete and audited recipes enter this extension'
    original = {key(r): recipe_digest(r) for r in old['recipes']}
    recipes = copy.deepcopy(old['recipes']); added = []
    for pop in old['populations']:
        name = pop['name']; exclusion_check(name)
        for d in [2, 3]:
            guard(); case = f'{name}-{d}d'
            source = next(r for r in old['recipes'] if r['name'] == name and r['dimension'] == d and r['label'] == 'mature_fine15')
            recipe = copy.deepcopy(source); recipe['label'] = 'long_local_fine15'; recipe['allocation'] = 'parent200_local100'
            core = name in CORE
            fit = H/('hierarchy-duration-maps-v1' if core else 'long-local-transfer-maps-v1')/case/'parent200_local100'
            evaluation = H/('hierarchy-duration-evaluation-v1' if core else 'long-local-transfer-evaluation-v1')/case
            fr, er = c.receipt(fit), c.receipt(evaluation)
            recipe['reference_and_development_coordinates'] = c.array(evaluation,
                'parent200_local100-per-view.f32.npy' if core else 'per-view-raw.f32.npy', [264192, d])
            recipe['development_fine_scores'] = c.array(evaluation,
                'parent200_local100-fine-recall.f64.npy' if core else 'fine-recall.f64.npy', [2048, 2])
            assert len(fr['fits']) == 16
            for window in recipe['windows']:
                w = window['window']; fit_record = fr['fits'][w]
                assert fit_record['fit']['epochs'] == 100
                assert fit_record['fit']['requested_seed'] == 202610182130+100*d+w
                receipt_path = window['development_nearest']['receipt_path']
                expected = window['development_nearest']['receipt_sha256']
                observed = fit_record['ancestry']['bindings'][receipt_path] if core else fit_record['graph_receipt_sha256']
                assert observed == expected == c.bind(receipt_path)
                window['raw_coordinates'] = c.array(fit, f'w{w:02d}-raw.f32.npy', [24576, d])
            recipe['scope'] = 'Fixed parent200/window/route/source/init;100 local epochs. Unequal training work350*262144 versusflat263*262144. Prepared descriptor,not nomination.'
            recipes.append(recipe); added.append(key(recipe))
    assert len(recipes) == 80 and len({key(r) for r in recipes}) == 80
    assert {key(r): recipe_digest(r) for r in recipes[:64]} == original
    result = {**old, 'utc': now(), 'recipes': recipes, 'bindings': c.bindings,
        'reserved_registry_sha256': c.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA),
        'scope': 'Common262K population:64 unchanged descriptors plus16 fullycompleted/auditedlocal100 recipes. No candidate selection orfreshsource opening. Explicitseparatequalification required fornewdescriptors.'}
    write(out/'catalog.json', result)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'catalog_sha256': sha(out/'catalog.json'), 'available_recipes': 80, 'previous_descriptors_bitidentical': 64,
        'added_recipes': added, 'verified_bindings': len(c.bindings), 'fresh_vectors_or_quality_opened': False})

if __name__ == '__main__': run()
