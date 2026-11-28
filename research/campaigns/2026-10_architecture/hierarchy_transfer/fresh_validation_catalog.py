"""Inventory reusable, fully completed recipes without opening reserved queries.

This is preparation, not a candidate nomination or a validation-opening contract.
The first catalog covers the common 262K reference population and three static
controls plus the fixed262K parent200/local33 hierarchy where wholly complete.
"""
import os
from pathlib import Path
import time
import numpy as np
from common import H, read, write, sha, now, guard
from support_dose_factorial_math import exclusion_check

CORE = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']
NREF, NQ = 262144, 2048
ALLOCATION = 'parent200_local33'


class Catalog:
    def __init__(self):
        self.bindings, self.receipts, self.arrays = {}, {}, {}

    def bind(self, path, expected=None):
        path = Path(path)
        key = str(path)
        if key not in self.bindings:
            self.bindings[key] = sha(path)
        if expected is not None:
            assert self.bindings[key] == expected, key
        return self.bindings[key]

    def completed(self, stage):
        root = H/stage
        if not (root/'terminal.json').exists():
            return False
        terminal = read(root/'terminal.json')
        self.bind(root/'terminal.json')
        if terminal['status'] != 'complete':
            return False
        self.bind(root/'summary.json', terminal['summary_sha256'])
        return True

    def receipt(self, root):
        path = Path(root)/'complete.json'
        if str(path) not in self.receipts:
            self.bind(path)
            r = read(path)
            assert r['status'] == 'complete'
            self.receipts[str(path)] = r
        return self.receipts[str(path)]

    def array(self, root, filename, shape=None):
        root = Path(root)
        # Reserved vectors must only be accessed by the later opening workflow.
        assert 'validation-query-roles-v1' not in root.parts
        path = root/filename
        r = self.receipt(root)
        digest = self.bind(path, r['files'][filename])
        if str(path) not in self.arrays:
            a = np.load(path, mmap_mode='r')
            self.arrays[str(path)] = {'path': str(path), 'sha256': digest,
                'shape': list(a.shape), 'dtype': a.dtype.str,
                'receipt_path': str(root/'complete.json'),
                'receipt_sha256': self.bind(root/'complete.json')}
        result = self.arrays[str(path)]
        if shape is not None:
            assert result['shape'] == list(shape), str(path)
        return result

    def population(self, name):
        assert self.completed('evaluation-panels-v1') and self.completed('training-panels-v1')
        roles, training = H/'evaluation-panels-v1'/name, H/'training-panels-v1'/name
        vectors = self.array(training, 'vectors.f32.npy')
        width = vectors['shape'][1]
        assert vectors['shape'][0] == NREF
        return {'name': name, 'references': NREF, 'development_queries': NQ,
            'reference_vectors': self.array(roles, 'reference-vectors.f32.npy', [NREF, width]),
            'reference_families': self.array(roles, 'reference-family.npy', [NREF]),
            'development_query_vectors': self.array(roles, 'query-vectors.f32.npy', [NQ, width]),
            'training_vectors': vectors, 'fresh_exclusion': exclusion_check(name),
            'input_normalization': 'ExistingFP32source-normalizedrole arrays; source search renormalizesFP64 identically to completed development searches.',
            'scope': 'ReferenceIDsandorder unchanged. No reservedquery vector array opened.'}

    def flat(self, name, d, label):
        key = f'{name}-{d}d'
        choices = {
            'small_whole250': ('parent-maps-v2', 'whole250-restart.f32.npy', 'static-evaluation-v2', 'whole250', 65536, 'source-search-v1'),
            'large_coarse200': ('large-maps-v1', 'coarse200.f32.npy', 'large-evaluation-v1', 'coarse200', 262144, 'large-source-search-v1'),
            'large_flat263long': ('large-maps-v1', 'flat263-long.f32.npy', 'large-evaluation-v1', 'flat263-long', 262144, 'large-source-search-v1'),
        }
        fitstage, coordinate, evalstage, oldlabel, support, searchstage = choices[label]
        assert all(self.completed(s) for s in [fitstage, evalstage, searchstage])
        fit, evaluation, search = H/fitstage/key, H/evalstage/key, H/searchstage/name
        er = self.receipt(evaluation)
        if evalstage == 'large-evaluation-v1':
            assert er['fit_receipt_sha256'] == self.bind(fit/'complete.json')
            assert er['source_receipt_sha256'] == self.bind(search/'complete.json')
        else:
            assert er['source_search_receipt_sha256'] == self.bind(search/'complete.json')
        return {'name': name, 'dimension': d, 'label': label, 'kind': 'static',
            'support_prefix_rows': support, 'reference_rows': NREF,
            'support_coordinates': self.array(fit, coordinate, [support, d]),
            'reference_and_development_coordinates': self.array(evaluation, oldlabel+'-projected.f32.npy', [NREF+NQ, d]),
            'development_scores': self.array(evaluation, oldlabel+'-recall.f64.npy', [NQ, 4]),
            'development_support_nearest': self.array(search, 'nearest-support.i32.npy', [NREF+NQ, 30]),
            'development_support_cosine': self.array(search, 'support-cosine.f64.npy', [NREF+NQ, 30]),
            'budgets': [15, 250, 2000, 16000], 'placement': 'project: standard15membership,100updates,60negatives,seed42,fixedreferenceFP32,rawfitframe',
            'reference_slice': [0, NREF], 'development_query_slice': [NREF, NREF+NQ]}

    def fine(self, name, d):
        key = f'{name}-{d}d'
        stages = (['scaled-parents-v1', 'scaled-local-source-v1', 'scaled-local-maps-v1', 'scaled-evaluation-v1']
                  if name in CORE else ['mature-transfer-parents-v1', 'mature-transfer-source-v1', 'mature-transfer-maps-v1', 'mature-transfer-evaluation-v1'])
        if not all(self.completed(s) for s in stages):
            return None
        parent, source, fit, evaluation = [H/s/key for s in stages]
        pr, sr, fr, er = [self.receipt(p) for p in [parent, source, fit, evaluation]]
        parent_coordinates = self.array(parent, 'parent200.f32.npy', [NREF, d])
        broad_coordinates = self.array(H/'large-maps-v1'/key, 'coarse200.f32.npy', [NREF, d])
        assert parent_coordinates['sha256'] == broad_coordinates['sha256']
        windows, local_source, local_fit = parent/ALLOCATION, source/ALLOCATION, fit/ALLOCATION
        wr, lsr, lfr = [self.receipt(p) for p in [windows, local_source, local_fit]]
        assert pr['window_receipts'][ALLOCATION] == self.bind(windows/'complete.json')
        assert sr['allocation_receipts'][ALLOCATION] == lfr['source_receipt_sha256'] == self.bind(local_source/'complete.json')
        assert fr['allocation_receipts'][ALLOCATION] == self.bind(local_fit/'complete.json')
        points_root = evaluation/ALLOCATION if name in CORE else evaluation
        route = self.array(local_source, 'route.u8.npy', [NREF+NQ])
        rows = []
        for w in range(16):
            root = local_source/f'w{w:02d}'
            r = self.receipt(root)
            assert lsr['windows'][w] == r
            assert lfr['fits'][w]['graph_receipt_sha256'] == self.bind(root/'complete.json')
            ids = self.array(windows, f'window{w:02d}-ids.i32.npy', [24576])
            assert r['window_ids_sha256'] == ids['sha256']
            rows.append({'window': w, 'training_indices': ids,
                'raw_coordinates': self.array(local_fit, f'w{w:02d}-raw.f32.npy', [24576, d]),
                'development_assigned_positions': self.array(root, 'assigned-positions.i32.npy'),
                'development_nearest': self.array(root, 'nearest.i32.npy'),
                'development_cosine': self.array(root, 'support-cosine.f64.npy')})
        return {'name': name, 'dimension': d, 'label': 'mature_fine15', 'kind': 'fine_parent_policy',
            'allocation': ALLOCATION, 'support_prefix_rows': NREF, 'reference_rows': NREF,
            'owner': self.array(windows, 'owner.i16.npy', [NREF]), 'reference_and_development_route': route,
            'reference_and_development_coordinates': self.array(points_root, 'per-view-raw.f32.npy', [NREF+NQ, d]),
            'development_fine_scores': self.array(points_root, 'fine-recall.f64.npy', [NQ, 2]),
            'windows': rows, 'broad_level': 'large_coarse200',
            'policy': {'15': 'exclusive_fine', '250': 'large_coarse200', '2000': 'large_coarse200', '16000': 'large_coarse200'},
            'placement': 'Route byfirst15large-support-neighbor majority,lowestlabelties;insertinrawlocalframe;retainroute-global15denominator.',
            'reference_slice': [0, NREF], 'development_query_slice': [NREF, NREF+NQ]}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    c = Catalog()
    registry_path = H/'validation-reserved-role-registry-v1.json'
    registry = read(registry_path)
    assert registry['status'] == 'reserved_unopened_for_quality'
    c.bind(registry_path)
    populations, recipes, pending = [], [], []
    for role in registry['roles']:
        guard()
        name = role['name']
        populations.append(c.population(name))
        for d in [2, 3]:
            recipes.extend(c.flat(name, d, label) for label in ['small_whole250', 'large_coarse200', 'large_flat263long'])
            recipe = c.fine(name, d)
            if recipe is None:
                pending.append({'name': name, 'dimension': d, 'label': 'mature_fine15',
                                'reason': 'Whole selected development stage not yet terminalcomplete; no partial quality read.'})
            else:
                recipes.append(recipe)
    assert len(populations) == 8 and len(recipes) >= 56
    catalog = {'status': 'prepared_catalog_not_opening_contract', 'utc': now(),
        'populations': populations, 'recipes': recipes, 'pending': pending,
        'bindings': c.bindings, 'reserved_registry_sha256': c.bind(registry_path),
        'fresh_vectors_source_truth_or_quality_opened': False,
        'scope': 'Completedcommon262Kreferencepopulation recipes only. No automaticcandidate choice orfreshvalidationpermission. Catalogdoesnotcoveroptionalmixture/million/factorialalternativesorstrongOpenAlexretainedcontrol;explicitextensionneededifnominated.'}
    write(out/'catalog.json', catalog)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'populations': len(populations), 'available_recipes': len(recipes), 'pending_recipes': len(pending),
        'verified_bindings': len(c.bindings), 'catalog_sha256': sha(out/'catalog.json'),
        'fresh_vectors_or_quality_opened': False,
        'not_yet_implemented': ['finalcandidatecontract', 'freshsourceandcohortworkflow', 'freshplacementinferenceandreport', 'strongOpenAlexconfirmationextension']})


if __name__ == '__main__':
    run()
