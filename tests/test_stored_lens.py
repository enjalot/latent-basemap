"""Synthetic adapter tests; no research assets or GPU."""
import json
import numpy as np
import pytest
from test_lens_bundle import candidate, cpu_threads, as_v3
from basemap.lens_bundle import Bundle, coordinate_identity, sha
from basemap.stored_lens import describe, transform_rows, main


def load_v4(candidate):
    as_v3(candidate)
    root, m, _, _, repin = candidate
    m['schema'] = 'lens-bundle-v4'
    m['inference'].update(engine='torch-cpu-fp32-residual-fixed256-v4',
        projection_padding='zero-fill-FP32-leading-real-rows-truncate-before-postprojection',
        projection_padding_value=0.0)
    m['clusters']['p3']['coordinate_identity'] = coordinate_identity(m, 'p3')
    h = repin()
    return Bundle(root, h, allow_candidate=True), h, m['input']['contract_id']


@pytest.mark.parametrize('ids', [np.array([9, 2, 9], 'i8'), np.array(['z', 'a', 'z'])])
def test_preserves_ids_order_and_exact_public_outputs(candidate, ids):
    b, h, c = load_v4(candidate)
    x = np.array([[3, 4, 0, 0], [0, 1, 2, 0], [0, 0, 0, 0]], 'f4')
    x.setflags(write=False)
    out, receipt = transform_rows(b, x, ids, input_contract=c, manifest_sha256=h, cluster='p3')
    assert np.array_equal(out['row_ids'], ids) and out['row_ids'] is not ids
    for k, v in b.project(x, input_contract=c).items():
        assert np.array_equal(out['projection__' + k], v)
    for k, v in b.assign(x, input_contract=c, cluster='p3').items():
        assert np.array_equal(out['assignment__' + k], v)
    assert receipt['projections']['p96']['dimension'] == 96
    assert receipt['projections']['p96']['postprojection']['mode'] == 'unit'
    assert receipt['clusters']['p3']['coordinate_identity'] == coordinate_identity(b.manifest, 'p3')
    assert receipt['projection_calls'] == 2 and not x.flags.writeable
    b.manifest['clusters']['p3']['thresholds']['leaf80']['radius'] = 999
    assert receipt['clusters']['p3']['thresholds']['leaf80']['radius'] == 2


@pytest.mark.parametrize('ids', [np.array([1]), np.array([1., 2.]), np.array([{}, {}], object)])
def test_bad_ids_rejected_before_projection(candidate, ids, monkeypatch):
    b, h, c = load_v4(candidate)
    monkeypatch.setattr(b, 'project', lambda *a, **k: pytest.fail('must not project'))
    with pytest.raises(ValueError):
        transform_rows(b, np.zeros((2, 4), 'f4'), ids, input_contract=c, manifest_sha256=h)


def test_receipt_rejects_manifest_mutation(candidate):
    b, h, c = load_v4(candidate)
    with pytest.raises(ValueError, match='hash'):
        describe(b, '0' * 64)
    b.manifest['projections']['p3']['dimension'] = 2
    with pytest.raises(ValueError, match='changed'):
        describe(b, h)


def test_cli_portable_receipt_and_no_overwrite(candidate, tmp_path, capsys):
    b, h, c = load_v4(candidate)
    x = tmp_path / 'rows.npy'; ids = tmp_path / 'ids.npy'; output = tmp_path / 'result.npz'
    np.save(x, np.zeros((2, 4), 'f4')); np.save(ids, np.array(['b', 'a']))
    base = ['--bundle', str(b.root), '--manifest-sha256', h, '--allow-candidate']
    assert main(['verify', *base]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified['projections']['p2']['dimension'] == 2
    argv = ['transform', *base, '--input', str(x), '--row-ids', str(ids),
            '--input-contract', c, '--cluster', 'p3', '--output', str(output)]
    assert main(argv) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['output_sha256'] == sha(output)
    with np.load(output, allow_pickle=False) as a:
        embedded = json.loads(a['receipt_json'].tobytes())
        assert embedded['manifest_sha256'] == h and embedded['selected_cluster'] == 'p3'
        assert a['row_ids'].tolist() == ['b', 'a']
        assert embedded['projections'] == receipt['projections']
    assert main(argv) == 2
    assert 'overwrite' in capsys.readouterr().err
    assert sha(output) == receipt['output_sha256']
    assert main(['verify', '--bundle', str(b.root), '--manifest-sha256', h]) == 2
    assert 'opt-in' in capsys.readouterr().err
