"""3D regression: run the same small pipeline with two copies of basemap.recipe and compare every output array.

  python tests/regression/regress3d.py <package root> <work dir>       build a map (shared inputs in <work dir>/inputs)
  python tests/regression/regress3d.py --compare <dir A> <dir B>        every .npy / .npz array and JSON number

Steps (CPU, deterministic): levels by plain spherical k-means, top --pca3, chain, rows, score, rooms, update with a
familiar + far-novel batch, score of the updated map. The levels and inputs are made once and shared, so both runs
start from the same map directory.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np


def inputs(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    if (d / 'base.f32.npy').exists():
        return
    rng = np.random.default_rng(20261129); D = 32
    def mix(c, n):
        lab = rng.integers(0, len(c), n); x = c[lab] + 0.12 * rng.standard_normal((n, D)); return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    c = rng.standard_normal((40, D)); c /= np.linalg.norm(c, axis=1, keepdims=True)
    nc = rng.standard_normal((5, D)); nc /= np.linalg.norm(nc, axis=1, keepdims=True)
    np.save(d / 'base.f32.npy', mix(c, 30000)); np.save(d / 'arrive.f16.npy', np.concatenate([mix(c, 3000), mix(nc, 3000)]).astype(np.float16))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from basemap.recipe.centroids import spherical_kmeans_minibatch
    X = np.load(d / 'base.f32.npy'); m = d / 'levels-map'
    for i, k in enumerate((64, 512, 2048)):
        (m / 'levels' / str(k)).mkdir(parents=True, exist_ok=True)
        np.save(m / 'levels' / str(k) / 'centroids.npy', spherical_kmeans_minibatch(X, k, seed=i, epochs=5, device='cpu'))
    (m / 'recipe.json').write_text(json.dumps({'sizes_coarse_to_fine': [64, 512, 2048], 'rows': len(X), 'dim': D}))


def run(pkg: str, work: Path):
    inp = work.parent / 'inputs'; inputs(inp)
    m = work / 'map'; shutil.rmtree(work, ignore_errors=True); shutil.copytree(inp / 'levels-map', m)
    env = dict(os.environ, PYTHONPATH=pkg, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4')
    def cli(*a):
        subprocess.run([sys.executable, '-m', 'basemap.recipe', *a], check=True, env=env, cwd=pkg)
    b, ar = str(inp / 'base.f32.npy'), str(inp / 'arrive.f16.npy')
    cli('top', '--map', str(m), '--pca3'); cli('chain', '--map', str(m), '--device', 'cpu')
    cli('rows', '--map', str(m), '--vectors', b, '--device', 'cpu', '--threads', '4')
    cli('score', '--map', str(m), '--vectors', b, '--queries', '256', '--device', 'cpu')
    cli('rooms', '--map', str(m), '--device', 'cpu', '--target-room-size', '1500')
    cli('update', '--map', str(m), '--vectors', ar, '--out', str(work / 'map-up'), '--device', 'cpu', '--threads', '4')
    cli('score', '--map', str(work / 'map-up'), '--vectors', b, ar, '--queries', '256', '--device', 'cpu', '--groups', '30000')


def arrays(d: Path):
    out = {}
    for f in sorted(d.rglob('*')):
        r = str(f.relative_to(d))
        if f.suffix == '.npy':
            out[r] = np.load(f)
        elif f.suffix == '.npz':
            z = np.load(f); out.update({f'{r}:{k}': z[k] for k in z.files})
        elif f.suffix == '.json':
            out[r] = json.loads(f.read_text())
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not any(t in k for t in ('seconds', '_s', 'wall', 'timings', 'utc', 'settings_file'))}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def compare(a: Path, b: Path):
    A, B = arrays(a), arrays(b); res = {'only_in_a': sorted(set(A) - set(B)), 'only_in_b': sorted(set(B) - set(A)), 'differ': [], 'identical': 0}
    for k in sorted(set(A) & set(B)):
        x, y = A[k], B[k]
        if isinstance(x, np.ndarray):
            same = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        elif k.endswith('recipe.json'):            # B may add keys (map_dim); every key of A must be unchanged
            same = all(strip(x).get(kk) == strip(y).get(kk) for kk in strip(x)); res.setdefault('recipe_keys_added', sorted(set(y) - set(x)))
        else:
            same = strip(x) == strip(y)
        if same:
            res['identical'] += 1
        else:
            res['differ'].append(k)
    print(json.dumps(res, indent=1)); return res


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        r = compare(Path(sys.argv[2]), Path(sys.argv[3])); sys.exit(1 if r['differ'] or r['only_in_a'] else 0)
    run(sys.argv[1], Path(sys.argv[2]))
