"""Extend the replay catalog only after whole studies and audits complete.

Factorial, stronger-parent, and million-support extensions are independent.
Their old descriptors remain unchanged. This prepares implementation replay;
it neither nominates candidates nor opens reserved queries.
"""
import argparse
import copy
import os
from pathlib import Path
import time
from common import H, guard, read, write, sha, now
from fresh_validation_catalog import Catalog, CORE, NREF, NQ
from fresh_validation_math import key, recipe_digest, REGISTRY_SHA


def static(c, name, d, label, support, fitroot, fitfile, evaluation, pointfile, scorefile,
           source, epochs, query_offset=NREF):
    fixed = c.array(fitroot, fitfile, [support, d])
    points = c.array(evaluation, pointfile, [query_offset+NQ, d])
    return {'name': name, 'dimension': d, 'label': label, 'kind': 'static',
        'support_prefix_rows': support, 'reference_rows': NREF, 'support_coordinates': fixed,
        'reference_and_development_coordinates': points,
        'development_scores': c.array(evaluation, scorefile, [NQ, 4]),
        'development_support_nearest': c.array(source, 'nearest-support.i32.npy', [query_offset+NQ, 30]),
        'development_support_cosine': c.array(source, 'support-cosine.f64.npy', [query_offset+NQ, 30]),
        'budgets': [15, 250, 2000, 16000],
        'placement': 'project: standard15membership,100updates,60negatives,seed42,fixedreferenceFP32,rawfitframe',
        'reference_slice': [0, NREF], 'development_query_slice': [query_offset, query_offset+NQ],
        'training_epochs': epochs, 'training_row_epochs': support*epochs}


def factorial(c, old):
    from support_dose_factorial_math import exclusion_check
    for stage in ['support-dose-factorial-maps-v1', 'support-dose-factorial-evaluation-v1',
                  'policy-comparisons-factorial-v1', 'dose-maps-v1', 'dose-evaluation-v1']:
        assert c.completed(stage)
    recipes = []
    for population in old['populations']:
        name = population['name']; exclusion_check(name)
        for d in [2, 3]:
            for label, rows, epochs in [('small200', 65536, 200), ('small800', 65536, 800), ('large800', 262144, 800)]:
                guard(); case = f'{name}-{d}d'
                fitroot = H/('dose-maps-v1' if label == 'small800' else 'support-dose-factorial-maps-v1')/case
                evaluation = H/('dose-evaluation-v1' if label == 'small800' else 'support-dose-factorial-evaluation-v1')/case
                source = H/('source-search-v1' if rows == 65536 else 'large-source-search-v1')/name
                fr, er = c.receipt(fitroot), c.receipt(evaluation)
                assert er['fit_receipt_sha256'] == c.bind(fitroot/'complete.json')
                record = fr['fits'][label] if label == 'small800' else fr['fits'][label]['fit']
                assert record['epochs'] == epochs and record['rows'] == rows
                assert record['row_epochs'] == rows*epochs and record['requested_seed'] == 202610181520+d
                recipe = static(c, name, d, label, rows, fitroot, label+'.f32.npy',
                    evaluation, label+'-projected.f32.npy', label+'-recall.f64.npy', source, epochs)
                recipe['scope'] = 'Fixed nested uniform support and uninterrupted training schedule. Row-epochs do not equate source search, graph or projection cost.'
                recipes.append(recipe)
    assert len(recipes) == 48
    return recipes


def million(c, old, intent):
    from million_support_pipeline_math import exclusion_check
    for stage in ['million-support-roles-v1', 'million-support-source-v2', 'million-support-maps-v2',
                  'million-support-evaluation-v2', 'million-support-report-v2']:
        assert c.completed(stage)
    backend = intent['source_backend_qualification']
    assert c.completed(backend['stage'])
    c.bind(H/backend['stage']/'summary.json', backend['summary_sha256'])
    c.bind(backend['release_manifest_path'], backend['release_manifest_sha256'])
    recipes = []
    for name in CORE:
        exclusion_check(name)
        assert any(p['name'] == name for p in old['populations'])
        role, source = H/'million-support-roles-v1'/name, H/'million-support-source-v2'/name
        rr, sr = c.receipt(role), c.receipt(source)
        assert rr['rows'] == sr['training_rows'] == 1048576
        assert rr['nested_prefix_rows'] == NREF
        assert sr['role_receipt_sha256'] == c.bind(role/'complete.json')
        for d in [2, 3]:
            guard(); case = f'{name}-{d}d'; fitroot = H/'million-support-maps-v2'/case
            evaluation = H/'million-support-evaluation-v2'/case
            fr, er = c.receipt(fitroot), c.receipt(evaluation)
            assert fr['source_receipt_sha256'] == c.bind(source/'complete.json')
            assert fr['fit']['epochs'] == 200 and fr['fit']['row_epochs'] == 209715200
            assert er['bindings'][str(fitroot/'complete.json')] == c.bind(fitroot/'complete.json')
            assert er['bindings'][str(source/'complete.json')] == c.bind(source/'complete.json')
            recipe = static(c, name, d, 'million200', 1048576, fitroot, 'million200.f32.npy', evaluation,
                'million200-projected.f32.npy', 'prefix262K-million200-recall.f64.npy', source, 200, 1048576)
            recipe['training_support'] = {'kind': 'qualified_rehydrated_million',
                'role_receipt_path': str(role/'complete.json'), 'role_receipt_sha256': c.bind(role/'complete.json'),
                'source_receipt_path': str(source/'complete.json'), 'source_receipt_sha256': c.bind(source/'complete.json'),
                'backend_qualification': backend}
            recipe['scope'] = '1M training support; main validation remains the same262K references. The larger1M reference population requires its separate qualified companion; this descriptor alone is not fresh evidence at1M references.'
            recipes.append(recipe)
    assert len(recipes) == 8
    return recipes


def backbone(c, old):
    from backbone_hierarchy_math import PART, PREFIX
    from support_dose_factorial_math import exclusion_check
    for stage in [PREFIX+s+'-v1' for s in ['parents', 'source', 'flat', 'maps', 'evaluation', 'report']]:
        assert c.completed(stage)
    recipes = []
    for population in old['populations']:
        name = population['name']; exclusion_check(name)
        for d in [2, 3]:
            guard(); case = f'{name}-{d}d'
            parent, source, fit, flatroot, evaluation = [H/(PREFIX+s+'-v1')/case
                for s in ['parents', 'source', 'maps', 'flat', 'evaluation']]
            pr, sr, fr, flatr, er = [c.receipt(root) for root in [parent, source, fit, flatroot, evaluation]]
            for path, digest in er['bindings'].items(): c.bind(path, digest)
            assert sr['parent_receipt_sha256'] == fr['parent_receipt_sha256'] == c.bind(parent/'complete.json')
            assert fr['source_receipt_sha256'] == c.bind(source/'complete.json')
            assert flatr['fit']['epochs'] == 413 and flatr['fit']['row_epochs'] == 108265472
            global_source = H/'large-source-search-v1'/name
            recipes.append(static(c, name, d, 'large_flat413long', NREF, flatroot, 'flat413-long.f32.npy',
                evaluation, 'flat413-long-projected.f32.npy', 'flat413_long-recall.f64.npy', global_source, 413))
            parent_coordinates = c.array(parent, 'parent263.f32.npy', [NREF, d])
            broad = next(r for r in old['recipes'] if r['name'] == name and r['dimension'] == d and r['label'] == 'large_flat263long')
            assert parent_coordinates['sha256'] == broad['support_coordinates']['sha256']
            windows, local_source, local_fit = parent/PART, source/PART, fit/PART
            wr, lsr, lfr = [c.receipt(p) for p in [windows, local_source, local_fit]]
            assert pr['window_receipts'][PART] == c.bind(windows/'complete.json')
            assert sr['allocation_receipts'][PART] == lfr['source_receipt_sha256'] == c.bind(local_source/'complete.json')
            assert fr['allocation_receipts'][PART] == c.bind(local_fit/'complete.json')
            assert lfr['total_row_epochs'] == 108265472
            window_records = []
            for w in range(16):
                root = local_source/f'w{w:02d}'; record = c.receipt(root); fitted = lfr['fits'][w]
                assert lsr['windows'][w] == record
                assert fitted['graph_receipt_sha256'] == c.bind(root/'complete.json')
                assert fitted['fit']['epochs'] == 100 and fitted['fit']['requested_seed'] == 202610182130+100*d+w
                ids = c.array(windows, f'window{w:02d}-ids.i32.npy', [24576])
                assert record['window_ids_sha256'] == ids['sha256']
                window_records.append({'window': w, 'training_indices': ids,
                    'raw_coordinates': c.array(local_fit, f'w{w:02d}-raw.f32.npy', [24576, d]),
                    'development_assigned_positions': c.array(root, 'assigned-positions.i32.npy'),
                    'development_nearest': c.array(root, 'nearest.i32.npy'),
                    'development_cosine': c.array(root, 'support-cosine.f64.npy')})
            recipes.append({'name': name, 'dimension': d, 'label': 'backbone_fine15', 'kind': 'fine_parent_policy',
                'allocation': PART, 'support_prefix_rows': NREF, 'reference_rows': NREF,
                'owner': c.array(windows, 'owner.i16.npy', [NREF]),
                'reference_and_development_route': c.array(local_source, 'route.u8.npy', [NREF+NQ]),
                'reference_and_development_coordinates': c.array(evaluation, 'per-view-raw.f32.npy', [NREF+NQ, d]),
                'development_fine_scores': c.array(evaluation, 'fine263-recall.f64.npy', [NQ, 2]),
                'windows': window_records, 'broad_level': 'large_flat263long',
                'policy': {'15': 'exclusive_fine', '250': 'large_flat263long', '2000': 'large_flat263long', '16000': 'large_flat263long'},
                'placement': 'Route byfirst15large-support-neighbor majority,lowestlabelties;insertinrawlocalframe;retainroute-global15denominator.',
                'reference_slice': [0, NREF], 'development_query_slice': [NREF, NREF+NQ],
                'training_row_epochs': 108265472,
                'scope': 'Parent263/local100 multiview policy. Parent training, partition, routing and local initialization change together. Flat413 matches total row-epochs, not source-search, graph or placement work.'})
    assert len(recipes) == 32
    return recipes


def static_blend(c, old):
    from fresh_static_composition import METHOD, ALPHAS, validate_recipes
    for stage in ['backbone-static-blend-evaluation-v1', 'backbone-static-blend-report-v1',
                  'backbone-static-blend-audit-v1', 'backbone-hierarchy-audit-v1']:
        assert c.completed(stage)
    available = {key(r): r for r in old['recipes']}; recipes = []
    for population in old['populations']:
        name = population['name']
        for d in [2, 3]:
            guard(); case = f'{name}-{d}d'; root = H/'backbone-static-blend-evaluation-v1'/case
            er = c.receipt(root)
            for p, digest in er['bindings'].items(): c.bind(p, digest)
            parent_key, local_key = case+'/large_flat263long', case+'/backbone_fine15'
            parent, local = available[parent_key], available[local_key]
            fitroot = H/'backbone-hierarchy-maps-v1'/case/'parent263_local100'; fit = c.receipt(fitroot)
            alignment = {'path': str(fitroot/'complete.json'), 'sha256': c.bind(fitroot/'complete.json')}
            assert er['zero_coordinate_and_score_replay_bitexact'] and fit['total_row_epochs'] == 108265472
            for alpha in ALPHAS:
                old_label = 'local_fraction'+format(alpha, 'g'); label = 'backbone_blend_local'+str(round(alpha*100))
                recipes.append({'name': name, 'dimension': d, 'label': label, 'kind': 'static',
                    'support_prefix_rows': NREF, 'reference_rows': NREF,
                    'reference_and_development_coordinates': c.array(root, old_label+'-projected.f32.npy', [NREF+NQ, d]),
                    'development_scores': c.array(root, old_label+'-recall.f64.npy', [NQ, 4]),
                    'budgets': [15, 250, 2000, 16000], 'reference_slice': [0, NREF], 'development_query_slice': [NREF, NREF+NQ],
                    'training_row_epochs': 108265472,
                    'composition': {'method': METHOD, 'local_fraction': alpha,
                        'parent_recipe_key': parent_key, 'parent_recipe_sha256': recipe_digest(parent),
                        'local_recipe_key': local_key, 'local_recipe_sha256': recipe_digest(local),
                        'alignment_receipt': alignment, 'alignments': [f['alignment'] for f in fit['fits']]},
                    'placement': 'Reuse both qualified dependency query placements; training-only similarity alignment after raw local insertion; fixed blend; score stored FP32 coordinates.',
                    'scope': 'One static map with two placement dependencies. Main reference scope is262K; any1M reference claim needs a separate completed descriptor and replay. Flat413 matches rowepochs, not edges/search/placement.'})
    assert len(recipes) == 64
    validate_recipes(old['recipes']+recipes, c.bind)
    return recipes


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); c = Catalog()
    intent = read(H/intent_name); c.bind(H/intent_name); write(out/'intent.json', intent)
    assert intent['status'] == 'catalog_extension_not_nomination_or_opening_contract'
    base = Path(intent['base_catalog']['path']); assert c.completed(base.parent.name)
    c.bind(base, intent['base_catalog']['sha256']); old = read(base)
    assert old['status'] == 'prepared_catalog_not_opening_contract' and not old['pending']
    assert old['reserved_registry_sha256'] == REGISTRY_SHA
    for p, digest in old['bindings'].items(): c.bind(p, digest)
    assert intent['audits'], 'A completed science audit is required before extending the catalog'
    for descriptor in intent['audits']:
        c.bind(descriptor['path'], descriptor['sha256'])
        assert read(descriptor['path'])['status'] in ['complete', 'passed']
    extension = intent['extension']; assert extension in ['factorial', 'million', 'backbone', 'static_blend']
    added = million(c, old, intent) if extension == 'million' else {'factorial': factorial, 'backbone': backbone, 'static_blend': static_blend}[extension](c, old)
    original = {key(r): recipe_digest(r) for r in old['recipes']}
    recipes = copy.deepcopy(old['recipes'])+added
    assert len({key(r) for r in recipes}) == len(recipes)
    assert {key(r): recipe_digest(r) for r in recipes[:len(original)]} == original
    result = {**old, 'utc': now(), 'recipes': recipes, 'bindings': c.bindings,
        'reserved_registry_sha256': c.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA),
        'scope': 'All previous descriptors unchanged; appended whollycompleted/audited'+extension+'recipes. This is an implementation inventory. Every added recipe needs old-query replay before any frozen fresh nomination.'}
    write(out/'catalog.json', result)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'extension': extension, 'catalog_sha256': sha(out/'catalog.json'), 'available_recipes': len(recipes),
        'previous_descriptors_bitidentical': len(original), 'added_recipes': [key(r) for r in added],
        'verified_bindings': len(c.bindings), 'fresh_vectors_or_quality_opened': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name', required=True)
    run(parser.parse_args().intent_name)
