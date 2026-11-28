"""Bind retained controls and the common heldout reference population."""
import os
from pathlib import Path
import time
import numpy as np
from common import H, C, PRIOR, read, write, sha, now, guard
from audit_validation_preparation import Audit
from fresh_validation_math import REGISTRY_SHA
from support_dose_factorial_math import exclusion_check

def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA)
    for stage in ['incumbent-roles-v2', 'incumbent-native-v2', 'incumbent-source-v2',
                  'incumbent-conditional-v2', 'incumbent-local-v3', 'incumbent-evaluation-v3']:
        a.stage(stage)
    old = H/'incumbent-roles-v2/openalex'; r = a.receipt(old)
    positions = a.array(old, 'original-reference-positions.i32.npy')
    assert r['references'] == len(positions) == len(np.unique(positions)) == 217782
    assert r['queries'] == 2048
    main = H/'evaluation-panels-v1/openalex'; a.receipt(main)
    for f in ['query-family.npy', 'query-rows.u32.npy', 'query-vector-digest.v16.npy']:
        np.testing.assert_array_equal(a.array(old, f), a.array(main, f))
    for f in ['reference-family.npy', 'reference-rows.u32.npy', 'reference-vector-digest.v16.npy']:
        np.testing.assert_array_equal(a.array(old, f), a.array(main, f)[positions])
    for filename in ['openalex-incumbent-intent-v2.json', 'openalex-incumbent-implementation-v2.json',
                     'incumbent-local-rerun-intent-v3.json', 'incumbent-local-replay-diagnosis-v1.json']:
        a.bind(H/filename)
    intent = read(H/'openalex-incumbent-intent-v2.json')
    for p, digest in read(H/'openalex-incumbent-implementation-v2.json')['retained_input_sha256'].items(): a.bind(p, digest)
    a.bind(C/'support4m-graph-v1/anchor_store_rows.u32.npy', intent['anchor_rows_sha256'])
    a.bind(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy', intent['support_vectors_sha256'])
    for head in intent['native_heads'].values(): a.bind(head['path'], head['sha256'])
    for number in range(128):
        guard(); key = f'2d-w{number:03d}'
        for root in [PRIOR/'openalex-4m-full-fit-v1'/key, PRIOR/'openalex-4m-window-graphs-full2d-v1'/key,
                     H/'incumbent-source-v2'/key, H/'incumbent-local-v3'/key]: a.receipt(root)
    catalog = {'status': 'prepared_retained_comparison_not_opening_contract', 'utc': now(),
        'reference_rows': 217782, 'development_queries': 2048, 'reserved_registry_sha256': REGISTRY_SHA,
        'common_reference_role': str(old), 'main_reference_positions': str(old/'original-reference-positions.i32.npy'),
        'controls': {'2': str(H/'incumbent-local-v3/selected085-2d.f32.npy'),
                     '3': str(H/'incumbent-conditional-v2/selected-3d.f32.npy')},
        'fresh_exclusion': exclusion_check('openalex'), 'bindings': a.bindings,
        'scope': 'Retained2D native+4M conditional100+85percent local mixture capped5;3D native+4Mconditional10 capped5. Shared217782 references disjoint from4M anchors and current training. Costs unequal, historical end-to-end runtime unknown.'}
    write(out/'catalog.json', catalog)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'catalog_sha256': sha(out/'catalog.json'), 'bindings': a.bindings, 'fresh_vectors_opened': False})

if __name__ == '__main__': run()
