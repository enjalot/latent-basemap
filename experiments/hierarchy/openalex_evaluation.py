"""Qualified old scoring/placement mathematics with new campaign ownership."""
import importlib.util
import os
import sys
import numpy as np
from hierarchy_common import C, H, ROOT, read, write, now, sha, checked, guard

DEPENDENCIES = ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1',
    'native-refinement-transport-math-code-v1', 'affine-totalcap-3d200-code-v1',
    'affine-partial-tsne-code-v1']
for name in DEPENDENCIES:
    sys.path.insert(0, str(C / name))
from campaign_native_local_cap import score, BUDGETS
from campaign_density_score import truth_arrays
from audit_native_init_result import verify_metrics, explicit_bootstrap
from local_cap_geometry import paired_bootstrap
from totalcap import totalcap, scalar_cap
from refinement_transport import transport
import partial_core as pc

METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
CONTROLS = ['selected', 'affine4M', 'native']
FIT = H / 'openalex-nsr60-full-v1'
OUT = H / 'openalex-nsr60-placement-v1'
SEARCH = C / 'large-tsne-2m-v1/placement-search'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def math_module(d):
    path = C / ('affine-bounded-code-v1' if d == 2 else 'affine-bounded-3d200-code-v1') / 'affine_displacement.py'
    spec = importlib.util.spec_from_file_location(f'hierarchy_affine_{d}', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def controls(d):
    selected = C / ('partial-dose-extension-v1' if d == 2 else 'affine-partial-tsne-v1')
    key = f'{d}d-i{100 if d == 2 else 10:05d}'
    return {
        'selected': (selected / f'maps/{key}/coordinates.f32.npy', selected / f'scores/{key}'),
        'affine4M': (C / f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy',
                     C / f'support4m-refinement-v2/scores/{d}d/affine'),
        'native': (C / f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy',
                   C / f'native-local-cap-v1/control-{d}d')}


def csr(nearest, cosine, n):
    from scipy import sparse
    weights = np.exp((cosine.astype(np.float64) - cosine.astype(np.float64).max(1, keepdims=True)) / .05)
    weights /= weights.sum(1, keepdims=True)
    assert np.isfinite(weights).all() and nearest.min() >= 0 and nearest.max() < n
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-15, rtol=0)
    return sparse.csr_matrix((weights.ravel(), nearest.astype(np.int32).ravel(),
                            np.arange(len(nearest)+1, dtype=np.int32)*30), shape=(len(nearest), n))


def qualify_old_kernel(d):
    """Repeat the selected recipe on32 old rows, before candidate quality."""
    check()
    reference, shift, center, scale, initial = pc.frame(d, 32)
    fixed = pc.array_sha(reference)
    expected = read(C / 'affine-partial-tsne-v1/qualification-first.json')['dimensions'][str(d)]
    assert fixed == expected['fixed_reference_sha256']
    nn = np.load(C / 'support4m-graph-v1/placement-search/nearest.u32.npy', mmap_mode='r')[:32]
    cos = np.load(C / 'support4m-graph-v1/placement-search/cosine.f32.npy', mmap_mode='r')[:32]
    partial = pc.new_partial(initial, reference, csr(nn, cos, 4000000))
    for _ in range(0, 100 if d == 2 else 10, 5):
        check(); pc.optimize(partial, 5)
    base = np.load(controls(d)['native'][0], mmap_mode='r')[:32]
    result, _ = totalcap(base, ((np.asarray(partial)+shift)/scale+center).astype(np.float32))
    expected_map = np.load(controls(d)['selected'][0], mmap_mode='r')[:32]
    np.testing.assert_array_equal(result.view(np.uint32), expected_map.view(np.uint32))
    assert fixed == pc.array_sha(reference)
    return {'dimension': d, 'selected_old32_rows_bit_exact': True,
            'fixed_reference_sha256': fixed, 'scale': scale, 'center': center.tolist()}


def macro(left, right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro']
        for field in ['field', 'decade', 'type'])
