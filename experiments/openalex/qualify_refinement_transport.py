"""CPU qualification of displacement interpolation; no t-SNE fit or score."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits
from refinement_transport import transport

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT = C/'native-refinement-transport-prep-v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*2**20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def scalar(direct, moves, nearest, similarity, radius=None, multiplier=None):
    out = []
    for i in range(len(direct)):
        weights = [float(np.exp((float(s)-float(max(similarity[i])))/.05)) for s in similarity[i]]
        total = sum(weights)
        shift = np.array([sum(weights[j]*float(moves[nearest[i, j], k]) for j in range(30))/total
                          for k in range(direct.shape[1])])
        length = float(np.sqrt(sum(float(s)**2 for s in shift)))
        scale = min(1., multiplier*radius[i]/length) if multiplier is not None and length else 1.
        out.append(direct[i].astype(np.float64)+scale*shift)
    return np.asarray(out, dtype=np.float32)


def run():
    started = time.monotonic(); deadline = min(time.time()+120, 1792283127)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if (OUT/'complete.json').exists():
        raise FileExistsError('Preserve preparation')
    execution = read(OUT/'execution.json')
    for path, expected in execution['input_sha256'].items():
        assert sha(Path(path)) == expected, path
    manifest = Path(__file__).with_name('manifest.json')
    assert sha(manifest) == execution['manifest_sha256']
    for name, expected in read(manifest).items():
        assert sha(manifest.parent/name) == expected
    def check():
        available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                             if s.startswith('MemAvailable:')))*1024
        if time.time() >= deadline or available < 16*2**30 or shutil.disk_usage(C).free < 150*2**30:
            raise RuntimeError('Transport-preparation resource/time limit')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Transport-preparation RSS cap')
    rng = np.random.default_rng(2026101755)
    direct = rng.normal(size=(71, 2)).astype(np.float32)
    direct[0, 0] = -0.
    moves = rng.normal(size=(512, 2))*.3
    nearest = rng.integers(0, 512, size=(71, 30), dtype=np.int32)
    similarity = rng.uniform(.2, .9, size=(71, 30)).astype(np.float32)
    radius = rng.uniform(0, .2, size=71); radius[0] = 0
    cases = []
    for cap in [None, 2.]:
        actual, fraction = transport(direct, moves, nearest, similarity, radius, cap)
        oracle = scalar(direct, moves, nearest, similarity, radius, cap)
        np.testing.assert_allclose(actual, oracle, atol=2e-7, rtol=1e-7)
        zero, _ = transport(direct, np.zeros_like(moves), nearest, similarity, radius, cap)
        np.testing.assert_array_equal(zero.view(np.uint32), direct.view(np.uint32))
        if cap:
            displacement = np.linalg.norm(actual.astype(np.float64)-direct, axis=1)
            rounding = 2*np.finfo(np.float32).eps*np.maximum(1, np.linalg.norm(direct.astype(np.float64), axis=1))
            assert np.all(displacement <= cap*radius+rounding)
            np.testing.assert_array_equal(actual[0], direct[0])
            assert (fraction < 1).any() and (fraction == 1).any()
        cases.append({'cap': cap, 'scalar_max_abs_error': float(np.max(abs(actual-oracle))),
                      'zero_displacement_bit_identity': True})
    # Constant translation must match the analytical translation to rounding tolerance.
    constant = np.tile([.25, -.5], (512, 1))
    actual, _ = transport(direct, constant, nearest, similarity)
    np.testing.assert_allclose(actual, (direct.astype(np.float64)+[.25, -.5]).astype(np.float32), atol=2e-7, rtol=1e-7)
    # Verify the zero-step control on every existing reference/development row.
    base = np.load(C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy', mmap_mode='r')
    nn = np.load(C/'large-tsne-2m-v1/placement-search/nearest.u32.npy', mmap_mode='r')
    sim = np.load(C/'large-tsne-2m-v1/placement-search/cosine.f32.npy', mmap_mode='r')
    fixed_radius = np.load(C/'native-local-cap-v1/radius-2d.f64.npy', mmap_mode='r')
    assert base.shape == (2005000, 2) and nn.shape == sim.shape == (2005000, 30)
    zeros = np.zeros((2000000, 2), dtype=np.float64)
    for begin in range(0, len(base), 16384):
        check(); end = min(begin+16384, len(base))
        for cap in [None, 2.]:
            points, _ = transport(base[begin:end], zeros, nn[begin:end], sim[begin:end], fixed_radius[begin:end], cap)
            np.testing.assert_array_equal(points.view(np.uint32), base[begin:end].view(np.uint32))
    result = {'status': 'passed_transport_math_only', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'execution_sha256': sha(OUT/'execution.json'), 'manifest_sha256': sha(manifest), 'cases': cases,
        'constant_translation_oracle_passed': True, 'zero_radius_cap_oracle_passed': True,
        'all2005000_original_coordinates_bit_identical_at_zero_anchor_movement': True,
        'same_rule_for_reference_and_development_queries': True,
        'new_fit_registered': False, 'training_runtime_prepared': False, 'new_quality_scores_computed': False,
        'GPU_used': False, 'final_test_queries_used': False, 'seconds': time.monotonic()-started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    check(); (OUT/'complete.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status': result['status'], 'seconds': result['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
