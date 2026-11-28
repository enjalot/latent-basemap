"""Bind the 1M-reference companion to exactly the same fixed main recipes."""
from pathlib import Path
import numpy as np
from common import H, read, sha, guard
from fresh_validation_math import Workflow, key, recipe_digest, REGISTRY_SHA

BUDGETS = [15, 250, 2000, 16000, 64000]
NREF, NQ, OLD = 1048576, 2048, 262144
IMPLEMENTATION = ['fresh_wide_math.py', 'fresh_wide_catalog.py', 'fresh_wide_source.py',
                  'fresh_wide_evaluate.py', 'fresh_wide_report.py']


def wide_digest(recipe):
    return recipe_digest(recipe)


def validate_opening(w, contract):
    block = contract.get('wide_reference_comparison')
    million_keys = {key(r) for r in w.recipes if r['support_prefix_rows'] == NREF}
    if million_keys:
        assert block, '1M-support nomination needs its qualified 1M-reference companion'
        assert million_keys <= set(block.get('recipe_keys', [])), 'Every nominated1M-support recipe must be present in the wide comparison'
    if not block:
        return
    assert block['references'] == NREF and block['budgets'] == BUDGETS
    assert block['metrics'] == {'truth_k': 15, 'source_tie_tolerance': 1e-12, 'global_denominator': 15}
    assert block['inference']['draws'] == 20000 and block['inference']['unit'] == 'unique query family'
    assert block['cohorts']['eligible_minimum_queries'] == 40
    assert block['cost_basis']['artifacts'] and block['margins'] and block['decision_rule'] and block['scope_limits']
    cp = Path(block['catalog']['path']); w.bind(cp, block['catalog']['sha256'])
    catalog = read(cp)
    terminal = read(cp.parent/'terminal.json'); assert terminal['status'] == 'complete'
    w.bind(cp.parent/'summary.json', terminal['summary_sha256'])
    assert read(cp.parent/'summary.json')['catalog_sha256'] == block['catalog']['sha256']
    assert catalog['status'] == 'prepared_wide_catalog_not_opening_contract'
    assert catalog['reserved_registry_sha256'] == REGISTRY_SHA
    available = {r['recipe_key']: r for r in catalog['recipes']}
    selected = block['recipe_keys']; assert selected and len(set(selected)) == len(selected)
    main = {key(r): r for r in w.recipes}
    for k in selected:
        assert k in main and available[k]['main_recipe_sha256'] == recipe_digest(main[k])
        r = available[k]
        if r['kind'] == 'fine_parent_policy':
            assert f"{r['name']}-{r['dimension']}d/{r['broad_level']}" in selected
    for filename in IMPLEMENTATION:
        path = str(Path(__file__).parent/filename)
        assert path in block['implementation_bindings']
    for p, digest in block['implementation_bindings'].items(): w.bind(p, digest)
    replayed = {}
    for descriptor in block['canary_stages']:
        root = Path(descriptor['path']); t = read(root/'terminal.json'); assert t['status'] == 'complete'
        assert t['summary_sha256'] == descriptor['summary_sha256']
        w.bind(root/'summary.json', descriptor['summary_sha256']); s = read(root/'summary.json')
        assert s['mode'] == 'development_canary' and not s['fresh_quality_opened']
        w.bind(root/'canary-qualification.json', s['canary_qualification_sha256'])
        q = read(root/'canary-qualification.json')
        assert q['status'] == 'passed' and not q['fresh_queries_opened']
        for c in q['checks']:
            assert c['bit_exact'] and c['queries'] >= 16 and c['references'] == NREF
            replayed[c['recipe_key']] = c['wide_recipe_sha256']
    for k in selected: assert replayed.get(k) == wide_digest(available[k])
    assert set(block['contrasts']) == {f"{available[k]['name']}-{available[k]['dimension']}d" for k in selected}
    for case, columns in block['contrasts'].items():
        names = {available[k]['label'] for k in selected if k.startswith(case+'/')}
        assert columns
        for c in columns:
            assert c['candidate'] in names and c['control'] in names
            assert c['budget'] in BUDGETS and np.isfinite(c['minimum_delta'])


class WideWorkflow:
    def __init__(self, intent_name):
        self.intent_path = H/intent_name; self.intent_sha = sha(self.intent_path)
        self.intent = read(self.intent_path)
        main = self.intent['main_intent']; path = Path(main['path'])
        assert path.parent == H and sha(path) == main['sha256']
        self.main = Workflow(path.name); self.mode = self.main.mode
        self.bindings = self.main.bindings; self.bind(self.intent_path, self.intent_sha)
        assert self.intent['mode'] == self.mode
        descriptor = self.intent['catalog']; path = Path(descriptor['path'])
        self.bind(path, descriptor['sha256']); self.catalog = read(path)
        assert self.catalog['status'] == 'prepared_wide_catalog_not_opening_contract'
        assert self.catalog['reserved_registry_sha256'] == REGISTRY_SHA
        terminal = read(path.parent/'terminal.json'); assert terminal['status'] == 'complete'
        self.bind(path.parent/'summary.json', terminal['summary_sha256'])
        assert read(path.parent/'summary.json')['catalog_sha256'] == descriptor['sha256']
        for p, digest in self.catalog['bindings'].items(): guard(); self.bind(p, digest)
        available = {r['recipe_key']: r for r in self.catalog['recipes']}
        selected = self.intent['recipe_keys']; assert selected and len(selected) == len(set(selected))
        self.recipes = [available[k] for k in selected]
        mainrecipes = {key(r): r for r in self.main.recipes}
        for r in self.recipes:
            assert r['main_recipe_sha256'] == recipe_digest(mainrecipes[r['recipe_key']])
            assert r['reference_slice'] == [0, NREF] and r['development_query_slice'] == [NREF, NREF+NQ]
            if r['kind'] == 'fine_parent_policy':
                assert f"{r['name']}-{r['dimension']}d/{r['broad_level']}" in selected
        self.populations = {p['name']: p for p in self.catalog['populations'] if any(r['name'] == p['name'] for r in self.recipes)}
        self.contract = None
        if self.mode == 'fresh':
            block = self.main.contract['wide_reference_comparison']
            assert block['catalog'] == descriptor and block['recipe_keys'] == selected
            self.contract = block

    def bind(self, *args): return self.main.bind(*args)
    def array(self, *args): return self.main.array(*args)
    def receipt(self, *args): return self.main.receipt(*args)
    def local_array(self, *args): return self.main.local_array(*args)


def upstream(w, root):
    root = Path(root); t = read(root/'terminal.json'); assert t['status'] == 'complete'
    w.bind(root/'summary.json', t['summary_sha256']); s = read(root/'summary.json')
    assert s['mode'] == w.mode and s['intent_sha256'] == w.intent_sha
    w.bind(root/'bindings.json', s['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): w.bind(p, digest)
    return s
