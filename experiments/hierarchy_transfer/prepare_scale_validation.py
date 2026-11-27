"""Bind completed scale studies into old-query qualification, never fresh opening.

The immutable plan fixes inventories and dependencies before its stages run.
Only hashes of completed upstream artifacts are resolved at execution time.
Existing numerical catalog/search/placement/scoring/audit engines are reused.
"""
import argparse
import copy
import os
from pathlib import Path
import time
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from fresh_validation_math import key, recipe_digest, REGISTRY_SHA

PLAN = 'fresh-scale-validation-plan-v1.json'
CORE = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']
EXTRA = ['large_flat413long', 'backbone_fine15', 'backbone_blend_local25',
         'backbone_blend_local50', 'backbone_blend_local75', 'backbone_blend_local100']
WIDE = ['small_whole250', 'large_coarse200', 'large_flat263long', 'mature_fine15',
        'long_local_fine15', 'backbone_fine15', 'large_flat413long', 'large800',
        'million200', 'backbone_blend_local25', 'backbone_blend_local50',
        'backbone_blend_local75', 'backbone_blend_local100']


def planned_keys(base):
    original = [key(r) for r in base['recipes']]
    assert len(original) == len(set(original)) == 128
    cases = {(r['name'], r['dimension']) for r in base['recipes']}
    assert len(cases) == 16 and {d for _, d in cases} == {2, 3}
    extra = [f'{n}-{d}d/{label}' for n, d in sorted(cases) for label in EXTRA]
    extra += [f'{n}-{d}d/million200' for n in CORE for d in [2, 3]]
    assert not set(original) & set(extra)
    assert len(extra) == len(set(extra)) == 104
    return set(original+extra)


def inventory(catalog, base):
    recipes = catalog['recipes']; available = {key(r): r for r in recipes}
    assert len(available) == len(recipes) == 232 and set(available) == planned_keys(base)
    for r in base['recipes']:
        assert recipe_digest(available[key(r)]) == recipe_digest(r), 'An old exact recipe changed'
    wide = [key(r) for r in recipes if r['name'] in CORE and r['label'] in WIDE]
    assert len(wide) == len(set(wide)) == 104
    assert all({r['label'] for r in recipes if r['name'] == n and r['dimension'] == d and key(r) in wide} == set(WIDE)
               for n in CORE for d in [2, 3])
    oa = [key(r) for r in recipes if r['name'] == 'openalex']; assert len(oa) == 30
    return {'main_keys': [key(r) for r in recipes], 'wide_keys': wide, 'retained_candidate_keys': oa}


def fixture():
    base = read(H/'fresh-validation-catalog-v4/catalog.json')
    catalog = copy.deepcopy(base)
    for k in sorted(planned_keys(base)-{key(r) for r in base['recipes']}):
        case, label = k.split('/'); name, suffix = case.rsplit('-', 1)
        catalog['recipes'].append({'name': name, 'dimension': int(suffix[:-1]), 'label': label})
    counts = inventory(catalog, base); negatives = []
    for name in ['missing_candidate', 'duplicate_candidate', 'old_descriptor_changed', 'wrong_representation']:
        bad = copy.deepcopy(catalog)
        if name == 'missing_candidate': bad['recipes'].pop()
        elif name == 'duplicate_candidate': bad['recipes'].append(copy.deepcopy(bad['recipes'][-1]))
        elif name == 'old_descriptor_changed': bad['recipes'][0]['placement'] += ' changed'
        else: bad['recipes'][-1]['name'] = 'unregistered-corpus'
        try: inventory(bad, base)
        except AssertionError: negatives.append(name)
        else: raise AssertionError('Inventory gate accepted '+name)
    return {'status': 'passed', 'exact_main_keys': len(counts['main_keys']), 'exact_wide_keys': len(counts['wide_keys']),
        'exact_retained_candidate_keys': len(counts['retained_candidate_keys']), 'negative_checks': negatives,
        'scope': 'Inventory binding only using synthetic pending descriptors; actual descriptor/array replay remains mandatory.'}


def frozen_intent(name, value):
    path = H/name
    assert path.parent == H and not path.exists(), 'Generated intent must be a new root-level immutable file'
    assert value.get('mode', 'development_canary') == 'development_canary' and 'opening_contract' not in value
    write(path, value); path.chmod(0o444)
    return {'path': str(path), 'sha256': sha(path)}


def completed(a, stage):
    folder, summary = a.stage(stage)
    return folder, summary, {'path': str(folder/'summary.json'), 'sha256': a.bind(folder/'summary.json')}


def prepare_catalog(plan, a, out):
    config = plan['catalog_chain'][out.name]
    base, bs, _ = completed(a, config['base_stage'])
    audits = [completed(a, s)[2] for s in config['audit_stages']]
    a.bind(base/'catalog.json', bs['catalog_sha256'])
    intent = {'status': 'catalog_extension_not_nomination_or_opening_contract', 'utc': now(),
        'base_catalog': {'path': str(base/'catalog.json'), 'sha256': bs['catalog_sha256']},
        'extension': config['extension'], 'audits': audits,
        'preparation_plan': {'path': str(H/PLAN), 'sha256': a.bind(H/PLAN)}}
    if config['extension'] == 'million': intent['source_backend_qualification'] = plan['source_backend_qualification']
    frozen_intent(config['intent_name'], intent)
    from fresh_scale_catalog import run
    run(config['intent_name'])
    summary = read(out/'summary.json'); assert summary['available_recipes'] == config['expected_recipes']
    assert len(summary['added_recipes']) == config['added_recipes']


def final_catalog(plan, a):
    folder, summary, _ = completed(a, plan['final_catalog_stage'])
    a.bind(folder/'catalog.json', summary['catalog_sha256']); catalog = read(folder/'catalog.json')
    base = plan['base_catalog']; a.bind(base['path'], base['sha256'])
    keys = inventory(catalog, read(base['path']))
    assert catalog['reserved_registry_sha256'] == REGISTRY_SHA and not catalog['pending']
    return {'path': str(folder/'catalog.json'), 'sha256': summary['catalog_sha256']}, catalog, keys


def prepare_main(plan, a):
    descriptor, catalog, keys = final_catalog(plan, a); stages = plan['main_replay']
    intent = {'status': 'development_replay_only_not_fresh_opening_contract', 'utc': now(),
        'mode': 'development_canary', 'catalog': descriptor, 'recipe_keys': keys['main_keys'],
        'development_query_positions': plan['old_query_positions'], 'source_stage': stages['source'],
        'evaluation_stage': stages['evaluation'], 'report_stage': stages['report'],
        'preparation_plan': {'path': str(H/PLAN), 'sha256': a.bind(H/PLAN)},
        'purpose': 'Replay all232 exact descriptors, including104 newly added scale/composition recipes and128 unchanged originals. Source, truth, cohorts, routing, coordinates and scores must replay exactly.',
        'scope': 'Qualification only. Sixteen existing exposed query families; no new ranking, nomination, inference or reserved-query opening. Recompute source for this exact intent; no silent source reuse.'}
    main = frozen_intent(stages['intent'], intent)
    audit = {'status': 'registered_before_replay_report', 'utc': now(), 'catalog_stage': plan['final_catalog_stage'],
        'expected_unique_recipes': 232, 'source_stages': [stages['source']], 'report_stages': [stages['report']],
        'old_queries_per_recipe': 16, 'expected_replay_cases_including_overlap': 232, 'expected_source_queries': 128,
        'preparation_plan': intent['preparation_plan']}
    return [main, frozen_intent(stages['audit_intent'], audit)]


def main_intent(plan, a):
    p = H/plan['main_replay']['intent']; a.bind(p); value = read(p)
    assert value['mode'] == 'development_canary' and 'opening_contract' not in value
    assert value['development_query_positions'] == plan['old_query_positions']
    assert len(value['recipe_keys']) == 232
    return {'path': str(p), 'sha256': a.bind(p)}


def prepare_wide_catalog(plan, a, out):
    descriptor, catalog, keys = final_catalog(plan, a)
    audits = [completed(a, s)[2] for s in plan['wide_catalog']['audit_stages']]
    config = plan['wide_catalog']
    intent = {'status': 'wide_catalog_preparation_not_nomination', 'utc': now(), 'main_catalog': descriptor,
        'recipe_keys': keys['wide_keys'], 'audits': audits,
        'preparation_plan': {'path': str(H/PLAN), 'sha256': a.bind(H/PLAN)}}
    frozen_intent(config['intent'], intent)
    from fresh_wide_catalog import run
    run(config['intent'])
    assert read(out/'summary.json')['available_recipes'] == 104


def prepare_wide(plan, a):
    stages = plan['wide_replay']; main = main_intent(plan, a)
    folder, summary, _ = completed(a, plan['wide_catalog']['stage'])
    a.bind(folder/'catalog.json', summary['catalog_sha256']); catalog = read(folder/'catalog.json')
    _, _, keys = final_catalog(plan, a)
    assert [r['recipe_key'] for r in catalog['recipes']] == keys['wide_keys']
    intent = {'status': 'development_replay_only_not_fresh_opening_contract', 'utc': now(), 'mode': 'development_canary',
        'main_intent': main, 'catalog': {'path': str(folder/'catalog.json'), 'sha256': summary['catalog_sha256']},
        'recipe_keys': keys['wide_keys'], 'source_stage': stages['source'], 'evaluation_stage': stages['evaluation'],
        'preparation_plan': {'path': str(H/PLAN), 'sha256': a.bind(H/PLAN)},
        'scope': 'All104 registered1M-reference descriptors; exactly the main16 exposed queries and query coordinates. Five budgets and full-distance witnesses. Recompute source for this intent. Qualification only, no nomination or fresh quality.'}
    return [frozen_intent(stages['intent'], intent)]


def prepare_retained(plan, a):
    config = plan['retained_replay']; main = main_intent(plan, a)
    _, _, keys = final_catalog(plan, a); assert len(keys['retained_candidate_keys']) == 30
    original = H/plan['retained_intent_template']; a.bind(original)
    intent = read(original)
    intent.update(utc=now(), main_intent=main, main_canary_report_stage=plan['main_replay']['report'],
        preparation_plan={'path': str(H/PLAN), 'sha256': a.bind(H/PLAN)},
        scope='All30 exact OpenAlex descriptors in the232-recipe catalog. Same16 exposed queries and qualified main placements; common217782 truth; unchanged retained engines and all-query scalar score oracle. No16-query ranking, nomination, inference or fresh opening.')
    assert intent['query_positions'] == plan['old_query_positions']
    for descriptor in intent['retained_qualifications']: a.bind(descriptor['path'], descriptor['sha256'])
    return [frozen_intent(config['intent'], intent)]


def run(mode):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/PLAN); plan = read(H/PLAN)
    assert plan['status'] == 'qualification_pipeline_not_nomination_or_fresh_opening'
    assert sha(H/'validation-reserved-role-registry-v1.json') == plan['reserved_registry_sha256'] == REGISTRY_SHA
    assert plan['old_query_positions'] == [0, 136, 272, 409, 545, 682, 818, 955, 1091, 1228, 1364, 1501, 1637, 1774, 1910, 2047]
    assert out.name in plan['preparation_stages'] and plan['preparation_stages'][out.name]['mode'] == mode
    for stage in plan['preparation_stages'][out.name]['after']: completed(a, stage)
    guard()
    if mode == 'catalog': prepare_catalog(plan, a, out); return
    if mode == 'wide_catalog': prepare_wide_catalog(plan, a, out); return
    generated = {'main': prepare_main, 'wide': prepare_wide, 'retained': prepare_retained}[mode](plan, a)
    for descriptor in generated: a.bind(descriptor['path'], descriptor['sha256'])
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'preparation_mode': mode, 'plan_sha256': a.bind(H/PLAN), 'generated_intents': generated,
        'bindings_sha256': sha(out/'bindings.json'), 'verified_bindings': len(a.bindings),
        'fresh_vectors_source_truth_or_quality_opened': False, 'candidate_nomination': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['catalog', 'main', 'wide_catalog', 'wide', 'retained'], required=True)
    run(p.parse_args().mode)
