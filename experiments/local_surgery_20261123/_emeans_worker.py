"""Subprocess worker running inside env/emeans to fit spherical e-means under the exclusive GPU lease."""
import json, queue, sys, threading, time
from pathlib import Path
import numpy as np
import torch
from faiss.contrib.e_means import Emeans

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))  # this checkout's root
from experiments.local_surgery_20261123.common import lease, check_gpu_free_min, log


def load_spec_meta(vec_spec: dict):
    """Return (total_rows, dim, reader_fn, gather_fn) for a vec_spec."""
    if vec_spec['mode'] == 'npy':
        arr = np.load(vec_spec['path'], mmap_mode='r')
        idx = np.load(vec_spec['indices_path']) if vec_spec.get('indices_path') else None
        n = len(idx) if idx is not None else len(arr)
        d = int(arr.shape[1])

        def read_block(a, b):
            if idx is None:
                return np.asarray(arr[a:b], np.float32)
            sel = idx[a:b]
            o = np.argsort(sel)
            out = np.empty((len(sel), d), np.float32)
            out[o] = np.asarray(arr[sel[o]], np.float32)
            return out

        def gather(rows):
            rows = np.asarray(rows, np.int64)
            if idx is None:
                o = np.argsort(rows)
                out = np.empty((len(rows), d), np.float32)
                out[o] = np.asarray(arr[rows[o]], np.float32)
                return out
            sel = idx[rows]
            o = np.argsort(sel)
            out = np.empty((len(rows), d), np.float32)
            out[o] = np.asarray(arr[sel[o]], np.float32)
            return out

        return n, d, read_block, gather

    if vec_spec['mode'] == 'concat':
        items = []
        starts = [0]
        d = None
        for it in vec_spec['items']:
            arr = np.load(it['path'], mmap_mode='r')
            idx = np.load(it['indices_path']) if it.get('indices_path') else None
            n_i = len(idx) if idx is not None else len(arr)
            d = int(arr.shape[1])
            items.append((arr, idx, n_i))
            starts.append(starts[-1] + n_i)
        total = starts[-1]

        def read_block(a, b):
            parts = []
            for (arr, idx, n_i), s0, s1 in zip(items, starts[:-1], starts[1:]):
                lo, hi = max(a, s0), min(b, s1)
                if lo >= hi:
                    continue
                if idx is None:
                    parts.append(np.asarray(arr[lo - s0:hi - s0], np.float32))
                else:
                    sel = idx[lo - s0:hi - s0]
                    o = np.argsort(sel)
                    out = np.empty((len(sel), d), np.float32)
                    out[o] = np.asarray(arr[sel[o]], np.float32)
                    parts.append(out)
            return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

        def gather(rows):
            rows = np.asarray(rows, np.int64)
            out = np.empty((len(rows), d), np.float32)
            for (arr, idx, n_i), s0, s1 in zip(items, starts[:-1], starts[1:]):
                m = (rows >= s0) & (rows < s1)
                if not m.any():
                    continue
                loc = rows[m] - s0
                if idx is None:
                    o = np.argsort(loc)
                    tmp = np.empty((len(loc), d), np.float32)
                    tmp[o] = np.asarray(arr[loc[o]], np.float32)
                    out[m] = tmp
                else:
                    sel = idx[loc]
                    o = np.argsort(sel)
                    tmp = np.empty((len(loc), d), np.float32)
                    tmp[o] = np.asarray(arr[sel[o]], np.float32)
                    out[m] = tmp
            return out

        return total, d, read_block, gather

    raise ValueError(f"Unknown mode: {vec_spec['mode']}")


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    k = int(spec['k'])
    seed = int(spec['seed'])
    epochs = int(spec['epochs'])
    out_path = Path(spec['out_path'])
    tag = spec['tag']

    n, d, read_block, gather = load_spec_meta(spec['vec_spec'])
    assert k <= n, f'k={k} > n={n}'

    from basemap.recipe.centroids import fit_spherical_emeans  # the fit itself moved to basemap/recipe/centroids.py
    t0 = time.monotonic()
    g = lease(f'emeans-{tag}')
    try:
        check_gpu_free_min(1024, f'emeans-{tag}')
        C_np, rec = fit_spherical_emeans(read_block, gather, n, d, k, seed=seed, epochs=epochs, device='cuda',
                                         log=lambda msg: log(f'emeans {tag}', msg))
        peak = rec['peak_bytes']
    finally:
        g.release()

    np.save(out_path, C_np.astype(np.float32))
    meta = {
        'tag': tag, 'k': k, 'n': n, 'd': d, 'epochs': epochs, 'seed': seed,
        'wall_s': round(time.monotonic() - t0, 2), 'peak_bytes': peak,
    }
    out_path.with_suffix('.fit.json').write_text(json.dumps(meta, indent=1))
    log(f'emeans {tag} DONE:', json.dumps(meta))


if __name__ == '__main__':
    main()
