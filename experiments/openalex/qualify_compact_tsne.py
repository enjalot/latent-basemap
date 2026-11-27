"""Small training-only FFT restart check for affinity-referencing checkpoints."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import resource
import shutil
import time
import numpy as np
from openTSNE import TSNE, affinity, nearest_neighbors
from threadpoolctl import threadpool_limits
from compact_tsne_state import capture, restore, same, save

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT = C/'compact-tsne-state-canary-v2'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def run():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert time.time() < 1792283127 and shutil.disk_usage(C).free >= 150*2**30
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    assert available >= 16*2**30
    assert importlib.metadata.version('openTSNE') == '1.0.4'
    if (OUT/'complete.json').exists():
        raise FileExistsError('Preserve canary')
    plan = read(OUT/'execution.json'); manifest = Path(__file__).with_name('manifest.json')
    assert sha(manifest) == plan['manifest_sha256']
    for name, digest in read(manifest).items():
        assert sha(manifest.parent/name) == digest
    for path, digest in plan['input_sha256'].items():
        assert sha(Path(path)) == digest
    x = np.asarray(np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    distances = np.maximum(0, np.sum(x*x, axis=1)[:, None]+np.sum(x*x, axis=1)[None]-2*x@x.T)
    np.fill_diagonal(distances, np.inf)
    nn = np.argsort(distances, axis=1)[:, :90]
    dist = np.sqrt(np.take_along_axis(distances, nn, axis=1))
    original = affinity.PerplexityBasedNN(perplexity=30,
        knn_index=nearest_neighbors.PrecomputedNeighbors(nn, dist), n_jobs=4, random_state=0)
    affinities = affinity.PrecomputedAffinities(original.P, normalize=False)
    p_before = affinities.P.data.copy()
    native = np.asarray(np.load(C/'training-generalization-v1/native-2d-training.f32.npy')[:512], dtype=np.float64)
    # Preserve established native scale; this canary has no development score.
    initial = native-native.mean(axis=0)
    binding = {'scope': 'discarded_512_training_anchor_restart_canary', 'openTSNE_version': '1.0.4',
               'execution_sha256': sha(OUT/'execution.json')}
    def fresh():
        model = TSNE(n_components=2, perplexity=30, learning_rate='auto', initial_momentum=.8,
                     final_momentum=.8, negative_gradient_method='fft', n_jobs=4, random_state=0)
        return model.prepare_initial(affinities=affinities, initialization=initial)
    full, split = fresh(), fresh()
    full.optimize(20, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    split.optimize(10, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    middle = capture(split, 10, binding); original_middle = pickle.dumps(middle, protocol=pickle.HIGHEST_PROTOCOL)
    save(OUT/'middle.pkl', middle)
    with (OUT/'middle.pkl').open('rb') as f:
        loaded = pickle.load(f)
    same(middle, loaded)
    split = restore(loaded, affinities, binding)
    split.optimize(10, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    kl_difference = same(capture(full, 20, binding), capture(split, 20, binding), kl_atol=1e-12)
    assert pickle.dumps(middle, protocol=pickle.HIGHEST_PROTOCOL) == original_middle
    same(middle, loaded)
    np.testing.assert_array_equal(affinities.P.data, p_before)
    assert time.monotonic()-started < 120
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < 4*2**30
    result = {'status': 'passed_512_anchor_canary_only', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'execution_sha256': sha(OUT/'execution.json'), 'manifest_sha256': sha(manifest),
        'continuous20_vs10_serialized10_arrays_exact': True, 'coordinates_gains_update_and_parameters_match_exactly': True,
        'KL_diagnostic_absolute_tolerance': 1e-12, 'KL_absolute_difference': kl_difference,
        'KL_scope': 'Parallel scalar error reduction; not optimizer state or a quality metric. Arrays remain bit-exact.',
        'loaded_and_caller_middle_state_unchanged': True, 'fixed_affinity_values_unchanged': True,
        'middle_bytes': (OUT/'middle.pkl').stat().st_size, 'middle_sha256': sha(OUT/'middle.pkl'),
        'arrays_for2m_checkpoint_bytes': 3*2000000*2*8,
        'storage_scope': 'Coordinate/gain/update arrays only; immutable jointP remains in the externally bound completed parent.',
        'full2M_restart_qualified': False, 'production_fit_registered': False,
        'new_quality_scores_computed': False, 'GPU_used': False, 'final_test_queries_used': False,
        'seconds': time.monotonic()-started}
    (OUT/'complete.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status': result['status'], 'seconds': result['seconds'], 'middle_bytes': result['middle_bytes']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
