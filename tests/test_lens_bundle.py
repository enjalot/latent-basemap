"""Small synthetic fixtures; no research data, network, GPU or pickle loads."""
import importlib.metadata
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch

from basemap.lens_bundle import Bundle, POST_RAW, POST_UNIT, coordinate_identity, main, sha


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / 'bundle'
    root.mkdir()
    w = {}
    for name in ['proj_in', 'down.0', 'up.0', 'blocks.0.0']:
        w[name + '.weight'] = (np.zeros((4, 4), 'f4') if name.startswith('blocks')
                               else np.eye(4, dtype='f4'))
        w[name + '.bias'] = np.zeros(4, 'f4')
    for dim in [2, 3]:
        w[f'display{dim}.weight'] = np.eye(4, dtype='f4')[:dim]
        w[f'display{dim}.bias'] = np.zeros(dim, 'f4')
    w['retrieval48.weight'] = np.zeros((48, 4), 'f4')
    w['retrieval48.weight'][:4] = np.eye(4, dtype='f4')
    w['retrieval48.bias'] = np.zeros(48, 'f4')
    np.savez(root / 'weights.npz', **w)
    refs = np.zeros((8, 3), 'f4')
    refs[:, 0] = [0, 0, 1, 2, 3, 4, 5, 6]
    clusters = dict(references=refs, fit_positions=np.arange(8, dtype='i8'),
                    leaf_labels=np.array([1, 0, 0, 1, 2, 2, 2, 2], 'i4'),
                    leaf_to_parent=np.array([0, 0, 1], 'i4'))
    np.savez(root / 'clusters.npz', **clusters)
    m = {
        'schema': 'lens-bundle-v2', 'status': 'candidate_unpromoted',
        'runtime': {p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'torch']},
        'input': {'dimension': 4, 'dtype': 'float32',
                  'preprocessing': 'stored-fp16-decoded-fp32-no-renormalization',
                  'contract_id': 'synthetic-stored-embedding-fixture'},
        'inference': {'engine': 'torch-cpu-fp32-residual-v2', 'cpu_threads': 4,
                      'interop_threads': 1, 'autocast': False, 'projection_batch': 256,
                      'assignment_batch': 128, 'distance': 'scipy-cdist-sqeuclidean-fp64',
                      'neighbors': 5, 'tie': 'distance-then-fit-position'},
        'models': {'m': {'architecture': 'residual-bottleneck-v1', 'weights': 'weights.npz',
                         'hidden': 4, 'neck': 4, 'layers': 2,
                         'heads': {'display2': 2, 'display3': 3, 'retrieval48': 48},
                         'source_checkpoint_sha256': 'a' * 64}},
        'projections': {f'p{d}': {'model': 'm', 'head': f'display{d}', 'dimension': d}
                        for d in [2, 3]}, 'clusters': {}, 'files': {},
    }
    m['projections']['p48'] = {'model': 'm', 'head': 'retrieval48', 'dimension': 48}
    def repin():
        for name in ['weights.npz', 'clusters.npz']:
            m['files'][name] = {'bytes': (root / name).stat().st_size,
                                'sha256': sha(root / name)}
        (root / 'manifest.json').write_text(json.dumps(m))
        return sha(root / 'manifest.json')
    repin()
    m['clusters']['p3'] = {
        'projection': 'p3', 'coordinate_identity': coordinate_identity(m, 'p3'),
        'source_checkpoint_sha256': 'a' * 64, 'arrays': 'clusters.npz',
        'policy': 'leaf80-else-parent80-else-unassigned-lexicographic-v2',
        'thresholds': {'leaf80': {'confidence': .6, 'radius': 2.},
                       'parent80': {'confidence': .8, 'radius': 9.}},
    }
    return root, m, w, clusters, repin


def load(candidate):
    root, m, _, _, repin = candidate
    return Bundle(root, repin(), allow_candidate=True), m['input']['contract_id']


def as_v3(candidate, width=96):
    root, m, w, clusters, repin = candidate
    m['schema'] = 'lens-bundle-v3'
    for spec in m['projections'].values():
        spec['postprojection'] = dict(POST_RAW)
    m['models']['m']['heads'][f'retrieval{width}'] = width
    w[f'retrieval{width}.weight'] = np.zeros((width, 4), 'f4')
    w[f'retrieval{width}.weight'][:4] = np.eye(4, dtype='f4')
    w[f'retrieval{width}.bias'] = np.zeros(width, 'f4')
    np.savez(root / 'weights.npz', **w)
    m['projections'][f'p{width}'] = {
        'model': 'm', 'head': f'retrieval{width}', 'dimension': width,
        'postprojection': dict(POST_UNIT),
    }
    repin()
    m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p3')
    return candidate


@pytest.mark.parametrize('width', [96, 192])
def test_v3_normalization_after_projection(candidate, width):
    as_v3(candidate, width)
    b, contract = load(candidate)
    # Includes zero and a norm distinct from the norm of the raw signed input.
    x = np.tile(np.array([[3, 4, 0, 0], [0, 0, 0, 0], [-6, 0, 0, 8]], 'f4'), (101, 1))
    original = x.copy()
    x.flags.writeable = False
    z = b.project(x, input_contract=contract)
    expected = np.zeros((len(x), width), 'f4')
    expected[:, :4] = np.maximum(x, 0)
    expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), np.float32(1e-30))
    np.testing.assert_array_equal(z[f'p{width}'], expected)
    np.testing.assert_array_equal(z['p3'], np.maximum(x[:, :3], 0))
    np.testing.assert_array_equal(z['p48'][:, :4], np.maximum(x, 0))
    np.testing.assert_array_equal(x, original)
    assert z[f'p{width}'].dtype == np.float32
    np.testing.assert_array_equal(b.project(x[::-1], input_contract=contract)[f'p{width}'][::-1], expected)
    assert b.project(x[:0], input_contract=contract)[f'p{width}'].shape == (0, width)


def test_v3_cluster_geometry_binding(candidate):
    root, m, w, clusters, repin = as_v3(candidate)
    refs = np.zeros((8, 96), 'f4')
    refs[:4, 0] = 1
    refs[4:, 1] = 1
    clusters['references'] = refs
    clusters['leaf_labels'] = np.array([0] * 4 + [1] * 4, 'i4')
    clusters['leaf_to_parent'] = np.array([0, 1], 'i4')
    np.savez(root / 'clusters.npz', **clusters)
    m['clusters']['p3']['projection'] = 'p96'
    repin()
    m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p96')
    b, contract = load(candidate)
    x = np.array([[100, 0, 0, 0], [0, 10, 0, 0]], 'f4')
    out = b.assign(x, input_contract=contract, cluster='p3')
    np.testing.assert_array_equal(out['leaf'], [0, 1])
    np.testing.assert_array_equal(out['radius_squared'], [2, 2])
    # Changing only the geometry cannot silently reuse the old cluster artifact.
    m['projections']['p96']['postprojection'] = dict(POST_RAW)
    with pytest.raises(ValueError, match='Cluster/model/input/batch mismatch'):
        Bundle(root, repin(), allow_candidate=True)


def test_v3_can_normalize_existing_48_head(candidate):
    _, m, _, _, _ = as_v3(candidate)
    m['projections']['p48']['postprojection'] = dict(POST_UNIT)
    b, contract = load(candidate)
    result = b.project(np.array([[3, 4, 0, 0]], 'f4'), input_contract=contract)
    np.testing.assert_array_equal(result['p48'][0, :4], np.array([.6, .8, 0, 0], 'f4'))
    assert np.count_nonzero(result['p48'][0, 4:]) == 0


@pytest.mark.parametrize('case', ['missing', 'unknown', 'epsilon', 'display', 'v2_field', 'v2_width'])
def test_projection_policy_rejection(candidate, case):
    root, m, _, _, repin = as_v3(candidate)
    spec = m['projections']['p96']
    if case == 'missing': del spec['postprojection']
    elif case == 'unknown': spec['postprojection']['implementation'] = 'torch-normalize'
    elif case == 'epsilon': spec['postprojection']['epsilon'] = 1e-12
    elif case == 'display': m['projections']['p3']['postprojection'] = dict(POST_UNIT)
    elif case == 'v2_width': m['schema'] = 'lens-bundle-v2'
    elif case == 'v2_field':
        # Reach the v2 projection validation with an otherwise legacy model.
        del m['models']['m']['heads']['retrieval96']
        del m['projections']['p96']
        _, _, weights, _, _ = candidate
        del weights['retrieval96.weight']; del weights['retrieval96.bias']
        np.savez(root / 'weights.npz', **weights)
        m['schema'] = 'lens-bundle-v2'
    with pytest.raises(ValueError): Bundle(root, repin(), allow_candidate=True)


def test_v3_rejects_overflowed_norm(candidate):
    root, m, w, _, repin = as_v3(candidate)
    w['retrieval96.weight'][:] = np.float32(1e20)
    np.savez(root / 'weights.npz', **w)
    repin()
    m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p3')
    b, contract = load(candidate)
    with pytest.raises(ValueError, match='Nonfinite postprojection norm'):
        b.project(np.ones((1, 4), 'f4'), input_contract=contract)


def test_known_projection_and_assignment(candidate):
    b, contract = load(candidate)
    x = np.array([[0, 0, 0, 0], [6, 0, 0, 0], [100, 0, 0, 0], [-1, 2, 3, 4]], 'f4')
    original = x.copy()
    x.flags.writeable = False
    out = b.project(x, input_contract=contract)
    np.testing.assert_array_equal(out['p2'], np.maximum(x[:, :2], 0))
    np.testing.assert_array_equal(out['p3'], np.maximum(x[:, :3], 0))
    np.testing.assert_array_equal(out['p48'][:, :4], np.maximum(x, 0))
    assert np.count_nonzero(out['p48'][:, 4:]) == 0
    np.testing.assert_array_equal(x, original)
    result = b.assign(x[:3], input_contract=contract, cluster='p3')
    # Equal-distance and vote ties use the first original fitted neighbor.
    assert result['leaf_vote'][0] == 1
    assert (result['level'][0], result['leaf'][0], result['parent'][0]) == (1, -1, 0)
    # Radius only breaks confidence ties: high-confidence remote queries survive.
    assert result['level'][2] == 2 and result['radius_squared'][2] > 8000
    assert b.project(x[:0], input_contract=contract)['p3'].shape == (0, 3)
    assert all(len(v) == 0 for v in b.assign(x[:0], input_contract=contract, cluster='p3').values())


def test_order_chunks_autocast_and_unassigned(candidate):
    b, contract = load(candidate)
    x = np.tile(np.array([[0, 0, 0, 0], [6, 0, 0, 0], [100, 0, 0, 0]], 'f4'), (100, 1))
    full = b.assign(x, input_contract=contract, cluster='p3')
    reverse = b.assign(x[::-1], input_contract=contract, cluster='p3')
    pieces = [b.assign(x[i:i+17], input_contract=contract, cluster='p3') for i in range(0, len(x), 17)]
    for key in full:
        np.testing.assert_array_equal(full[key], reverse[key][::-1])
        np.testing.assert_array_equal(full[key], np.concatenate([a[key] for a in pieces]))
    for i in range(3):
        single = b.assign(x[i:i+1], input_contract=contract, cluster='p3')
        for key in full:
            np.testing.assert_array_equal(single[key], full[key][i:i+1])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = b.project(x, input_contract=contract)
    for key, value in b.project(x, input_contract=contract).items():
        np.testing.assert_array_equal(actual[key], value)
    root, m, _, _, repin = candidate
    m['clusters']['p3']['thresholds'] = {k: {'confidence': 1., 'radius': 0.} for k in ['leaf80', 'parent80']}
    rejected = Bundle(root, repin(), allow_candidate=True).assign(x[:1], input_contract=contract, cluster='p3')
    assert (rejected['level'][0], rejected['leaf'][0], rejected['parent'][0]) == (0, -1, -1)


@pytest.mark.parametrize('case', ['contract', 'dtype', 'nonfinite', 'not_fp16', 'rows', 'shape'])
def test_input_contract(candidate, case):
    b, contract = load(candidate)
    x = np.zeros((1, 4), 'f4')
    if case == 'contract': contract = 'different-encoder'
    if case == 'dtype': x = x.astype('f8')
    if case == 'nonfinite': x[0, 0] = np.nan
    if case == 'not_fp16': x[0, 0] = .123456789
    if case == 'rows': x = np.zeros((4097, 4), 'f4')
    if case == 'shape': x = np.zeros((1, 3), 'f4')
    with pytest.raises(ValueError): b.project(x, input_contract=contract)


@pytest.mark.parametrize('case', ['opt_in', 'manifest', 'head', 'batch', 'engine', 'projection',
                                  'coordinate', 'checkpoint', 'path', 'runtime', 'extra',
                                  'asset', 'weights', 'object', 'shape', 'symlink'])
def test_integrity_failures(candidate, case, tmp_path):
    root, m, w, _, repin = candidate
    identity = repin()
    allow = True
    if case == 'opt_in': allow = False
    elif case == 'manifest': identity = '0' * 64
    elif case == 'head': m['models']['m']['heads']['display2'] = 3
    elif case == 'batch': m['inference']['projection_batch'] = 64
    elif case == 'engine': m['inference']['engine'] = 'numpy-fp32-residual-v1'
    elif case == 'projection': m['clusters']['p3']['projection'] = 'p2'
    elif case == 'coordinate': m['clusters']['p3']['coordinate_identity'] = 'b' * 64
    elif case == 'checkpoint': m['clusters']['p3']['source_checkpoint_sha256'] = 'b' * 64
    elif case == 'path': m['models']['m']['weights'] = '../weights.npz'
    elif case == 'runtime': m['runtime']['torch'] = 'unsupported-version'
    elif case == 'extra': (root / 'extra').write_text('unexpected')
    elif case == 'asset':
        with (root / 'weights.npz').open('ab') as handle: handle.write(b'changed')
    elif case == 'weights':
        w['proj_in.bias'] += 1
        np.savez(root / 'weights.npz', **w)
    elif case == 'object': np.savez(root / 'weights.npz', payload=np.array([{}], object))
    elif case == 'shape':
        w['proj_in.bias'] = np.zeros(3, 'f4')
        np.savez(root / 'weights.npz', **w)
    elif case == 'symlink':
        external = tmp_path / 'external.npz'
        (root / 'weights.npz').rename(external)
        (root / 'weights.npz').symlink_to(external)
    if case not in ['opt_in', 'manifest', 'extra', 'asset']: identity = repin()
    with pytest.raises(ValueError): Bundle(root, identity, allow_candidate=allow)


def test_threads_fail_closed(candidate):
    b, contract = load(candidate)
    torch.set_num_threads(1)
    try:
        with pytest.raises(ValueError, match='thread policy'):
            b.project(np.zeros((1, 4), 'f4'), input_contract=contract)
    finally:
        torch.set_num_threads(4)


def test_cli(candidate, tmp_path, capsys):
    root, m, _, _, repin = candidate
    pin = repin()
    common = ['--bundle', str(root), '--manifest-sha256', pin, '--allow-candidate']
    assert main(['verify', *common]) == 0
    assert json.loads(capsys.readouterr().out)['manifest_sha256'] == pin
    x = tmp_path / 'input.npy'
    np.save(x, np.zeros((2, 4), 'f4'))
    output = tmp_path / 'output.npz'
    args = ['--input', str(x), '--input-contract', m['input']['contract_id'], '--output', str(output)]
    assert main(['project', *common, *args]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['status'] == 'candidate_unpromoted' and receipt['rows'] == 2
    with np.load(output, allow_pickle=False) as z: assert z['p48'].shape == (2, 48)
    before = output.read_bytes()
    assert main(['project', *common, *args]) == 2
    assert output.read_bytes() == before
    args[-1] = str(root / 'result.npz')
    assert main(['project', *common, *args]) == 2
    assert not (root / 'result.npz').exists()
    args[-1] = str(tmp_path / 'assigned.npz')
    assert main(['assign', *common, *args, '--cluster', 'p3']) == 0
    with np.load(args[-1], allow_pickle=False) as z: assert z['leaf'].shape == (2,)
    assert not list(tmp_path.glob('.lens-result-*'))


def test_module_cli_and_import(candidate):
    root, _, _, _, repin = candidate
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '4',
           'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
    base = [sys.executable, '-m', 'basemap.lens_bundle', 'verify', '--bundle', str(root),
            '--manifest-sha256', repin()]
    bad = subprocess.run(base, env=env, capture_output=True, text=True, timeout=20)
    assert bad.returncode == 2 and 'opt-in' in bad.stderr
    good = subprocess.run(base + ['--allow-candidate'], env=env, capture_output=True, text=True, timeout=20)
    assert good.returncode == 0 and json.loads(good.stdout)['verified']
    imported = subprocess.run([sys.executable, '-c',
                               "import sys; import basemap.lens_bundle; assert 'torch' not in sys.modules"],
                              env=env, capture_output=True, text=True, timeout=20)
    assert imported.returncode == 0, imported.stderr


def test_readonly_and_mmap_are_warning_free(candidate, tmp_path, monkeypatch):
    b, contract = load(candidate)
    x = np.tile(np.array([[0, 1, 2, 3], [6, 0, 0, 0], [100, 0, 0, 0]], 'f4'), (100, 1))
    expected = b.project(x, input_contract=contract)
    expected_assignment = b.assign(x, input_contract=contract, cluster='p3')
    readonly = x.copy()
    readonly.flags.writeable = False
    path = tmp_path / 'readonly.npy'
    np.save(path, x)
    original_bytes = path.read_bytes()
    mapped = np.load(path, allow_pickle=False, mmap_mode='r')
    original_from_numpy = torch.from_numpy
    wrapped = []
    def require_writable(array):
        assert array.flags.writeable and array.flags.c_contiguous
        wrapped.append(array)
        return original_from_numpy(array)
    monkeypatch.setattr(torch, 'from_numpy', require_writable)
    # The wrapper assertion also catches regression after Torch's one-time warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for rows in [readonly, mapped]:
            actual = b.project(rows, input_contract=contract)
            assignment = b.assign(rows, input_contract=contract, cluster='p3')
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
            for key in expected_assignment:
                np.testing.assert_array_equal(assignment[key], expected_assignment[key])
            np.testing.assert_array_equal(rows, x)
        assert not caught
    assert all(not np.shares_memory(a, readonly) and not np.shares_memory(a, mapped) for a in wrapped)
    assert path.read_bytes() == original_bytes
    wrapped.clear()
    b.project(x, input_contract=contract)
    assert all(np.shares_memory(a, x) for a in wrapped), 'Writable contiguous chunks should not be copied'


def as_v4(candidate):
    root, m, w, clusters, repin = as_v3(candidate)
    m['schema'] = 'lens-bundle-v4'
    m['inference'].update(
        engine='torch-cpu-fp32-residual-fixed256-v4',
        projection_padding='zero-fill-FP32-leading-real-rows-truncate-before-postprojection',
        projection_padding_value=0.0,
    )
    m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p3')
    return candidate


def test_v4_request_partition_invariance(candidate, monkeypatch):
    root, m, w, _, repin = as_v4(candidate)
    rng = np.random.default_rng(2401)
    for key, value in w.items():
        w[key] = rng.normal(0, .2, value.shape).astype('f4')
    np.savez(root / 'weights.npz', **w)
    repin()
    m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p3')
    b, contract = load(candidate)
    x = rng.normal(size=(309, 4)).astype('f2').astype('f4')
    x.flags.writeable = False
    full = b.project(x, input_contract=contract)
    assigned = b.assign(x, input_contract=contract, cluster='p3')
    calls = []
    original = torch.nn.functional.linear

    def observe(z, *args, **kwargs):
        calls.append(len(z))
        return original(z, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, 'linear', observe)
    for batch in [1, 17, 64, 128, 256]:
        order = rng.permutation(len(x))
        parts = [b.project(x[ix], input_contract=contract)
                 for ix in [order[i:i + batch] for i in range(0, len(x), batch)]]
        decisions = [b.assign(x[order[i:i + batch]], input_contract=contract, cluster='p3')
                     for i in range(0, len(x), batch)]
        for name in full:
            np.testing.assert_array_equal(np.concatenate([a[name] for a in parts]), full[name][order])
        for name in assigned:
            np.testing.assert_array_equal(np.concatenate([a[name] for a in decisions]), assigned[name][order])
    assert calls and set(calls) == {256}
    calls.clear()
    assert all(len(v) == 0 for v in b.project(x[:0], input_contract=contract).values())
    assert calls == []


@pytest.mark.parametrize('case', ['missing', 'value', 'batch', 'old_engine', 'v3_identity'])
def test_v4_policy_and_identity_rejection(candidate, case):
    root, m, _, _, repin = as_v3(candidate)
    old_identity = coordinate_identity(m, 'p3')
    as_v4(candidate)
    assert coordinate_identity(m, 'p3') != old_identity
    if case == 'missing': del m['inference']['projection_padding']
    elif case == 'value': m['inference']['projection_padding_value'] = 1.0
    elif case == 'batch': m['inference']['projection_batch'] = 64
    elif case == 'old_engine': m['inference']['engine'] = 'torch-cpu-fp32-residual-v2'
    elif case == 'v3_identity': m['clusters']['p3']['coordinate_identity'] = old_identity
    with pytest.raises(ValueError):
        Bundle(root, repin(), allow_candidate=True)


@pytest.mark.parametrize('rows', [0, 17, 129, 257])
@pytest.mark.parametrize('schema', [2, 4])
def test_project_and_assign_one_projection(candidate, rows, schema):
    if schema == 4:
        as_v3(candidate)
        _, m, _, _, _ = candidate
        m['schema'] = 'lens-bundle-v4'
        m['inference'].update(engine='torch-cpu-fp32-residual-fixed256-v4',
            projection_padding='zero-fill-FP32-leading-real-rows-truncate-before-postprojection',
            projection_padding_value=0.0)
        m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p3')
    root, m, _, _, repin = candidate
    h = repin()
    class CountedBundle(Bundle):
        calls = 0
        def project(self, *args, **kwargs):
            self.calls += 1
            return super().project(*args, **kwargs)
    b = CountedBundle(root, h, allow_candidate=True)
    c = m['input']['contract_id']
    x = np.resize(np.array([[0, 0, 0, 0], [6, 0, 0, 0], [100, 0, 0, 0]], 'f4'), (rows, 4))
    x.flags.writeable = False
    coordinates, assignments = b.project_and_assign(x, input_contract=c, cluster='p3')
    assert b.calls == 1
    for actual, expected in [(coordinates, b.project(x, input_contract=c)),
                             (assignments, b.assign(x, input_contract=c, cluster='p3'))]:
        assert actual.keys() == expected.keys()
        for key in actual:
            assert actual[key].dtype == expected[key].dtype
            assert actual[key].shape == expected[key].shape
            assert actual[key].tobytes() == expected[key].tobytes()
    with pytest.raises(TypeError):
        b.project_and_assign(x, input_contract=c, cluster='p3', coordinates=coordinates)
