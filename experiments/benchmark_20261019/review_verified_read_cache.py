"""Independently check the read-cache facade at the frozen producer boundary."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from .publish_first_test_gate import binding, read, write


def review(packet_path, test_job_path, output):
    assert not output.exists()
    from . import projection_search, source_store, verified_read_cache as wrapper
    from basemap import run_controller
    expected = {
        'implementation': '17b8b77b77b574ac68a00cc6903e8daa41fdc97ed24314faa39b426b85844cac',
        'producer': 'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa',
        'source_store_implementation': '798c49eee512340a25e81c23676a60be2cff1c1eaf2ff2994552a4a17068a295',
        'cache_consumer': '8e16061fac4b6e6f78ce975083e0e83f6312d0fceb7ead0748ad6ebd43bad483',
    }
    packet = read(packet_path)
    for key, digest in expected.items():
        assert packet[key]['sha256'] == digest
        assert binding(packet[key]['path'])['sha256'] == digest
    tests = read(test_job_path)
    assert tests['status'] == 'complete' and tests['returncode'] == 0
    suite = ET.parse(tests['expected_outputs'][0]).getroot().find('testsuite')
    assert int(suite.attrib['tests']) == 6
    assert all(int(suite.attrib.get(k, 0)) == 0 for k in ('errors', 'failures', 'skipped'))
    repo = Path(__file__).resolve().parents[2]
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snap = read(tests[key]['path'])
        for item in expected:
            p = Path(packet[item]['path'])
            assert snap['files'][str(p.relative_to(repo))] == expected[item]
    # The scheduler retains benchmark/production modules but excludes the
    # top-level tests directory. Record that limit instead of claiming a test
    # source snapshot that does not exist; production module hashes are above.
    test_file = repo / 'tests/test_benchmark_20261019_verified_read_cache.py'

    (producer, producer_path, spec, _, _, _, stage, roles) = wrapper._verify_packet(packet_path, packet)
    source_spec = spec['inputs']['source_vector_store_manifest']
    original_factory = source_store.open_verified_store
    raw = original_factory(source_spec)
    cache = wrapper.VerifiedRoleReadCache(shape=raw.shape, dtype=raw.dtype,
                                         identity=raw.identity, role_bindings=roles)
    witnesses = []
    rng = np.random.default_rng(20261019)
    try:
        for name, item in sorted(roles.items()):
            selectors = np.load(item['selector_path'], mmap_mode='r', allow_pickle=False)
            positions = np.unique(np.r_[0, len(selectors)-1, rng.choice(len(selectors), 64, replace=False)])
            rows = np.asarray(selectors[positions], dtype=np.int64)
            # Repeated and reversed selectors also test arbitrary request order.
            rows = np.r_[rows[::-1], rows[:5]]
            a, b = raw.read_rows(rows), cache.read_rows(rows)
            assert a.dtype == b.dtype == raw.dtype and a.shape == b.shape
            assert a.tobytes() == b.tobytes()
            order = np.argsort(rows, kind='stable')
            an = projection_search._read_block(raw, rows, 0, len(rows), order=order)
            bn = projection_search._read_block(cache, rows, 0, len(rows), order=order)
            assert an.dtype == bn.dtype == np.float32 and an.tobytes() == bn.tobytes()
            witnesses.append({'role': name, 'rows': len(rows),
                              'selectors_sha256': hashlib.sha256(rows.tobytes()).hexdigest(),
                              'raw_bytes_sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                              'normalized_bytes_sha256': hashlib.sha256(an.tobytes()).hexdigest()})
    finally:
        raw.close()
        cache.close()

    # Run the real build/audit sequence against production metadata. Use a
    # fresh diagnostic output and intercept its first GPU allocation explicitly.
    diagnostic_dir = output.parent / (output.stem + '-metadata-intercept')
    assert not diagnostic_dir.exists()
    diagnostic_dir.mkdir()
    intercepted_spec = dict(spec, output_dir=str(diagnostic_dir / 'producer-output'))
    intercept_path = diagnostic_dir / 'producer-spec.json'
    write(intercept_path, intercepted_spec)
    views = []
    counts = {'open_calls': 0, 'read_calls': 0, 'requested_rows': 0}
    def make_view(requested, chunk_rows, factory, counters):
        original = factory(requested, read_chunk_rows=chunk_rows)
        row_cache = wrapper.VerifiedRoleReadCache(shape=original.shape, dtype=original.dtype,
                                                  identity=original.identity, role_bindings=roles)
        view = wrapper.CacheBackedVerifiedStore(original, row_cache, counters)
        views.append(view)
        return view
    class MetadataBoundaryReached(Exception):
        pass
    class Pool:
        def set_limit(self, *, size):
            assert size == spec['gpu_memory_cap_bytes']
    def stop_empty(shape, dtype=None):
        assert tuple(shape) == (spec['roles']['train']['rows'], source_spec['shape'][1])
        assert len(views) == 2 and views[0]._closed and not views[1]._closed
        for item in roles.values():
            rows = np.load(item['selector_path'], mmap_mode='r', allow_pickle=False)[:128]
            got = views[1].read_rows(rows)
            saved = np.load(item['vectors_path'], mmap_mode='r', allow_pickle=False)[:128]
            assert got.dtype == saved.dtype and got.tobytes() == saved.tobytes()
        raise MetadataBoundaryReached('manager stopped before first GPU allocation')
    fake_modules = {
        'cupy': SimpleNamespace(get_default_memory_pool=lambda: Pool(), empty=stop_empty, float32=np.float32),
        'cuvs': SimpleNamespace(), 'cuvs.neighbors': SimpleNamespace(cagra=object()),
    }
    saved_modules = {k: sys.modules.get(k) for k in fake_modules}
    lease = run_controller.require_active_lease
    try:
        sys.modules.update(fake_modules)
        run_controller.require_active_lease = lambda: {'controller_id': 'cpu-metadata-intercept'}
        result, counts = wrapper.run_frozen_producer(producer, intercept_path, source_spec, make_view, counts)
    finally:
        run_controller.require_active_lease = lease
        for k, value in saved_modules.items():
            if value is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = value
        for view in views:
            view.close()
    assert result['status'] == 'failed' and 'MetadataBoundaryReached' in result['error']
    assert counts == {'open_calls': 2, 'read_calls': 3, 'requested_rows': 384}
    assert all(view._closed for view in views)
    assert source_store.open_verified_store is original_factory
    assert not Path(spec['output_dir']).exists()
    record = {
        'schema': 'benchmark-manager-verified-read-cache-admission-v1',
        'status': 'admitted', 'failures': [], 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
        'packet': binding(packet_path), 'reviewer': binding(__file__), 'unit_test_job': binding(test_job_path),
        'current_test_source': binding(test_file), 'test_source_retained_by_scheduler': False,
        'stage_receipt': packet['stage_receipt'], 'raw_and_normalized_byte_witnesses': witnesses,
        'production_metadata_intercept': {'spec': binding(intercept_path),
            'receipt': binding(diagnostic_dir / 'producer-output/search_receipt.json'), 'calls': counts},
        'frozen_producer': packet['producer'], 'test_role_values_read': False,
        'scope': 'Exact raw read facade; original producer performs all search, batching, normalization, reranking and scatter. No claim of deterministic CAGRA candidates or acceptance of prior failed staged-search qualification.',
    }
    write(output, record)
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('packet', 'test-job', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    result = review(a.packet, a.test_job, a.output)
    print(json.dumps({'status': result['status'], 'witnesses': len(result['raw_and_normalized_byte_witnesses'])}))
