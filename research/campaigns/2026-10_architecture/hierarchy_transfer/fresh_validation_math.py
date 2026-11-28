"""Shared contract gate and query-only validation bookkeeping.

Development replay is the default implementation qualification. Fresh queries
require a separately frozen nomination contract; a prepared catalog is not one.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from common import H, read, sha, guard

BUDGETS = [15, 250, 2000, 16000]
REGISTRY_SHA = '90e027fe59aece3897b4f2fd8589ac69f03276626a86b8319fd2aff103fa4e3b'


def key(recipe):
    return f"{recipe['name']}-{recipe['dimension']}d/{recipe['label']}"


def recipe_digest(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def upstream(w, root, allow_source_reuse=False):
    root = Path(root)
    terminal = read(root/'terminal.json'); assert terminal['status'] == 'complete'
    w.bind(root/'summary.json', terminal['summary_sha256'])
    summary = read(root/'summary.json'); assert summary['mode'] == w.mode
    if summary['intent_sha256'] != w.intent_sha:
        assert allow_source_reuse
        reuse = w.intent['source_reuse']
        assert root.name == reuse['stage'] == w.intent['source_stage']
        assert terminal['summary_sha256'] == reuse['summary_sha256']
        assert summary['intent_sha256'] == reuse['intent_sha256']
        w.bind(root/'intent.json', reuse['intent_sha256'])
        previous = read(root/'intent.json')
        for field in ['mode', 'catalog', 'recipe_keys', 'development_query_positions', 'opening_contract']:
            assert previous.get(field) == w.intent.get(field), 'Source reuse cannot change scientific roles or recipes'
    w.bind(root/'bindings.json', summary['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): w.bind(p, digest)
    return summary


def subset_truth(indptr, ids, mass, positions):
    offsets, selected, weights = [0], [], []
    for q in positions:
        lo, hi = indptr[q:q+2]
        selected.append(ids[lo:hi]); weights.append(mass[lo:hi])
        offsets.append(offsets[-1] + int(hi-lo))
    return np.asarray(offsets, np.int64), np.concatenate(selected), np.concatenate(weights)


def geometry_labels(nearest, cosine, training_nn, profile):
    distance = np.sqrt(np.maximum(0, 2-2*cosine))
    valid = (distance[:, 0] > 1e-7) & (distance[:, 29] > distance[:, 0]+1e-9)
    lid = np.full(len(nearest), np.nan)
    lid[valid] = 28/np.sum(np.log(distance[valid, 29, None]/distance[valid, :29]), axis=1)
    degree = np.bincount(training_nn[:, :15].ravel(), minlength=65536)
    hubs = degree[nearest[:, :15]].mean(1)
    radius_cut = profile['distance_quantiles_k15'][3]
    lid_cut = profile['local_dimension_bias_corrected_MLE']['30']['quantiles'][3]
    labels = {
        'support_density': ['dense' if x <= radius_cut else 'sparse' for x in distance[:, 14]],
        'local_dimension': ['degenerate' if not np.isfinite(x) else 'low' if x <= lid_cut else 'high' for x in lid],
        'neighbor_hubness': ['low' if x <= 15 else 'high' for x in hubs],
    }
    return labels, {'radius15': distance[:, 14], 'lid30': lid, 'neighbor-indegree': hubs}, {
        'radius15median': radius_cut, 'lid30median': lid_cut, 'mean_indegree_threshold': 15}


class Workflow:
    def __init__(self, intent_name):
        self.bindings = {}
        self.mode = 'development_canary'  # deny reserved vectors while parsing
        self.intent_path = H/intent_name
        self.intent_sha = self.bind(self.intent_path)
        self.intent = read(self.intent_path)
        mode = self.intent['mode']
        assert mode in ['development_canary', 'fresh']
        self.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA)
        catalog_path = Path(self.intent['catalog']['path'])
        self.bind(catalog_path, self.intent['catalog']['sha256'])
        self.catalog = read(catalog_path)
        assert self.catalog['status'] == 'prepared_catalog_not_opening_contract'
        assert self.catalog['reserved_registry_sha256'] == REGISTRY_SHA
        terminal = read(catalog_path.parent/'terminal.json')
        assert terminal['status'] == 'complete'
        self.bind(catalog_path.parent/'summary.json', terminal['summary_sha256'])
        for path, digest in self.catalog['bindings'].items():
            guard(); self.bind(path, digest)
        available = {key(r): r for r in self.catalog['recipes']}
        selected = self.intent['recipe_keys']
        assert len(selected) == len(set(selected)) and selected
        self.recipes = [available[k] for k in selected]
        from fresh_static_composition import validate_recipes
        validate_recipes(self.recipes, self.bind)
        for recipe in self.recipes:
            if recipe['kind'] == 'fine_parent_policy':
                for level in recipe['policy'].values():
                    if level != 'exclusive_fine':
                        assert f"{recipe['name']}-{recipe['dimension']}d/{level}" in selected
        self.populations = {p['name']: p for p in self.catalog['populations']
                            if any(r['name'] == p['name'] for r in self.recipes)}
        assert all(r['reference_rows'] == 262144 and r['support_prefix_rows'] in [65536, 262144, 1048576]
                   for r in self.recipes), 'Only qualified nested support sets and the common262K population'
        for recipe in self.recipes:
            if recipe['support_prefix_rows'] == 1048576:
                assert recipe['kind'] == 'static'
                assert recipe['development_query_slice'] == [1048576, 1050624]
                support = recipe['training_support']
                assert support['kind'] == 'qualified_rehydrated_million'
                for stage, field in [('million-support-roles-v1', 'role'), ('million-support-source-v2', 'source')]:
                    path = H/stage/recipe['name']/'complete.json'
                    assert support[field+'_receipt_path'] == str(path)
                    self.bind(path, support[field+'_receipt_sha256'])
                backend = support['backend_qualification']
                root = H/backend['stage']
                terminal = read(root/'terminal.json'); assert terminal['status'] == 'complete'
                assert terminal['summary_sha256'] == backend['summary_sha256']
                self.bind(root/'summary.json', backend['summary_sha256'])
                summary = read(root/'summary.json')
                assert summary['mode'] == 'development_canary' and summary['qualified_source_queries'] >= 64
                assert summary['fresh_vectors_source_truth_or_quality_opened'] is False
                self.bind(backend['release_manifest_path'], backend['release_manifest_sha256'])
                qualified = read(backend['release_manifest_path'])
                launch = read(root/'launch.json'); self.bind(root/'launch.json')
                assert launch['release_manifest'] == backend['release_manifest_path']
                assert launch['release_sha256'] == backend['release_manifest_sha256']
                for filename in ['fresh_support_scale.py', 'million_support_math.py']:
                    self.bind(Path(__file__).parent/filename, qualified[filename])
        self.contract = None
        if mode == 'fresh':
            descriptor = self.intent['opening_contract']
            self.bind(descriptor['path'], descriptor['sha256'])
            contract = read(descriptor['path'])
            assert contract['status'] == 'frozen_before_first_fresh_source_outcome'
            assert contract['catalog'] == self.intent['catalog']
            assert contract['reserved_registry_sha256'] == REGISTRY_SHA
            assert contract['recipe_keys'] == selected
            required = ['reference_population', 'metrics', 'budgets', 'cohorts',
                        'margins', 'inference', 'cost_basis', 'selection_basis',
                        'canary_stages', 'implementation_bindings', 'contrasts',
                        'decision_rule', 'scope_limits']
            assert all(contract.get(k) for k in required)
            assert contract['budgets'] == BUDGETS
            assert contract['reference_population']['rows'] == 262144
            assert contract['metrics']['truth_k'] == 15
            assert contract['metrics']['source_tie_tolerance'] == 1e-12
            assert contract['metrics']['global_denominator'] == 15
            assert contract['inference']['draws'] == 20000
            assert contract['inference']['unit'] == 'unique query family'
            assert contract['cohorts']['eligible_minimum_queries'] == 40
            assert contract['cohorts']['geometry_support_prefix_rows'] == 65536
            assert contract['cohorts']['boundary_owner_fraction_threshold'] == .8
            assert contract['cost_basis']['artifacts']
            for filename in ['fresh_validation_math.py', 'fresh_validation_source.py',
                             'fresh_validation_evaluate.py', 'fresh_validation_report.py']:
                path = str(Path(__file__).parent/filename)
                assert path in contract['implementation_bindings']
            for p, digest in contract['implementation_bindings'].items():
                self.bind(p, digest)
            replayed, composed_replays = {}, {}
            for descriptor in contract['canary_stages']:
                root = Path(descriptor['path'])
                self.bind(root/'summary.json', descriptor['summary_sha256'])
                terminal = read(root/'terminal.json')
                assert terminal['status'] == 'complete'
                assert terminal['summary_sha256'] == descriptor['summary_sha256']
                assert read(root/'summary.json')['mode'] == 'development_canary'
                qualification = root/'canary-qualification.json'
                if qualification.exists():
                    expected = read(root/'summary.json')['canary_qualification_sha256']
                    self.bind(qualification, expected)
                    canary = read(qualification)
                    assert canary['status'] == 'passed' and not canary['fresh_queries_opened']
                    for check in canary['checks']:
                        assert check['bit_exact'] and check['queries'] >= 16
                        replayed[check['recipe_key']] = check['recipe_sha256']
                        if check.get('composition_code_sha256'):
                            composed_replays[check['recipe_key']] = check['composition_code_sha256']
            for recipe in self.recipes:
                assert replayed.get(key(recipe)) == recipe_digest(recipe), 'Every exact recipe requires successful old-query replay'
                if recipe.get('composition'):
                    path = str(Path(__file__).parent/'fresh_static_composition.py')
                    assert path in contract['implementation_bindings']
                    assert composed_replays.get(key(recipe)) == contract['implementation_bindings'][path], 'Composite placement code requires exact qualification'
            for case, contrasts in contract['contrasts'].items():
                names = {r['label'] for r in self.recipes
                         if f"{r['name']}-{r['dimension']}d" == case}
                assert names and contrasts
                for c in contrasts:
                    assert c['candidate'] in names and c['control'] in names
                    assert c['budget'] in BUDGETS
                    assert np.isfinite(c['minimum_delta'])
            assert set(contract['contrasts']) == {
                f"{r['name']}-{r['dimension']}d" for r in self.recipes}
            # The stronger practical OpenAlex control is part of the same
            # nomination; it must be qualified before any fresh-source read.
            from fresh_incumbent_math import validate_opening
            validate_opening(self, contract)
            from fresh_retained_candidates import validate_opening as validate_retained_candidates
            validate_retained_candidates(self, contract)
            from fresh_wide_math import validate_opening as validate_wide_opening
            validate_wide_opening(self, contract)
            self.contract = contract
        else:
            positions = np.asarray(self.intent['development_query_positions'], np.int32)
            assert len(positions) >= 16 and len(np.unique(positions)) == len(positions)
            assert np.all((positions >= 0) & (positions < 2048))
        # Only after every gate succeeds may bind/array access fresh vectors.
        self.mode = mode

    def bind(self, path, expected=None):
        path = Path(path)
        if 'validation-query-roles-v1' in path.parts and path.name == 'query-vectors.f32.npy':
            assert self.mode == 'fresh', 'Reserved query vectors require frozen opening contract'
        name = str(path)
        if name not in self.bindings:
            self.bindings[name] = sha(path)
        if expected is not None:
            assert self.bindings[name] == expected, name
        return self.bindings[name]

    def array(self, descriptor):
        self.bind(descriptor['path'], descriptor['sha256'])
        if 'receipt_path' in descriptor:
            self.bind(descriptor['receipt_path'], descriptor['receipt_sha256'])
        a = np.load(descriptor['path'], mmap_mode='r')
        if 'shape' in descriptor:
            assert list(a.shape) == descriptor['shape']
            assert a.dtype.str == descriptor['dtype']
        return a

    def receipt(self, root):
        path = Path(root)/'complete.json'
        self.bind(path)
        receipt = read(path)
        assert receipt['status'] == 'complete'
        return receipt

    def local_array(self, root, filename):
        root = Path(root)
        r = self.receipt(root)
        return self.array({'path': str(root/filename), 'sha256': r['files'][filename]})

    def query_role(self, name):
        root = H/('validation-query-roles-v1' if self.mode == 'fresh' else 'evaluation-panels-v1')/name
        r = self.receipt(root)
        if self.mode == 'fresh':
            registry = read(H/'validation-reserved-role-registry-v1.json')
            entry = next(x for x in registry['roles'] if x['name'] == name)
            assert self.bind(root/'complete.json') == entry['receipt_sha256']
        positions = np.arange(2048, dtype=np.int32) if self.mode == 'fresh' else np.asarray(
            self.intent['development_query_positions'], np.int32)
        families = self.local_array(root, 'query-family.npy')[positions]
        assert len(np.unique(families)) == len(families)
        return root, positions, families


def fixtures():
    ip = np.array([0, 2, 3, 6]); ids = np.array([1, 7, 4, 2, 6, 8])
    mass = np.array([.5, .5, 1., 1., .5, .5])
    got = subset_truth(ip, ids, mass, [2, 0])
    for actual, expected in zip(got, [[0, 3, 5], [2, 6, 8, 1, 7], [1, .5, .5, .5, .5]]):
        np.testing.assert_array_equal(actual, expected)
    w = Workflow.__new__(Workflow); w.mode = 'development_canary'; w.bindings = {}
    try:
        w.bind(H/'validation-query-roles-v1/openalex/query-vectors.f32.npy')
    except AssertionError:
        pass
    else:
        raise AssertionError('Reserved vectors must remain inaccessible before opening gate')
    return {'status': 'passed', 'ragged_reordered_truth_subset': True,
            'reserved_vector_access_denied_without_opening_contract': True}
