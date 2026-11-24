"""Subprocess worker running inside env/emeans to fit spherical e-means under the exclusive GPU lease."""
import json, queue, sys, threading, time
from pathlib import Path
import numpy as np
import torch
from faiss.contrib.e_means import Emeans

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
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

    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    g = lease(f'emeans-{tag}')
    try:
        torch.cuda.reset_peak_memory_stats()
        check_gpu_free_min(1024, f'emeans-{tag}')
        em = Emeans(d, k, nepochs=epochs, seed=seed, spherical=True)
        # Small arrays (<= 4 GiB fp32): load in GPU memory directly
        if n * d * 4 <= 4 * (1024 ** 3):
            X = read_block(0, n)
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)).cuda()
            del X
            C, _ = em.train(Xt)
            del Xt
        else:
            # Streamed H2 block order (65,536-row blocks, shuffled within blocks)
            init_idx = np.sort(rng.choice(n, k, replace=False))
            start_parts = [gather(init_idx[a:a + 65536]) for a in range(0, k, 65536)]
            start = np.concatenate(start_parts, axis=0)
            start = start / np.maximum(np.linalg.norm(start, axis=1, keepdims=True), 1e-12)
            em.begin(n, torch.from_numpy(np.ascontiguousarray(start, np.float32)).cuda())
            del start, start_parts

            BLOCK = 65536
            nblk = (n + BLOCK - 1) // BLOCK
            rs = np.random.default_rng(seed + 7)
            B = int(em.recipe['batch_size'])
            P = 1 << 18

            def blocks(order, depth=4):
                q = queue.Queue(depth)
                end = object()
                err_tag = object()
                stop_ev = threading.Event()

                def work():
                    try:
                        for j in order:
                            if stop_ev.is_set():
                                break
                            a = int(j) * BLOCK
                            x = read_block(a, min(n, a + BLOCK))
                            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                            q.put(x[rs.permutation(len(x))])
                    except BaseException as exc:
                        q.put((err_tag, exc))
                    finally:
                        q.put(end)

                th = threading.Thread(target=work, daemon=True)
                th.start()
                try:
                    while True:
                        item = q.get()
                        if item is end:
                            break
                        if isinstance(item, tuple) and len(item) == 2 and item[0] is err_tag:
                            raise RuntimeError(f'emeans reader thread failed: {item[1]!r}') from item[1]
                        yield item
                finally:
                    stop_ev.set()
                    # Drain queue so reader thread can exit cleanly if blocked on q.put
                    while th.is_alive():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            th.join(timeout=0.05)

            for e, nrows in enumerate(em.recipe['epoch_rows']):
                fed = 0
                inb = 0
                buf = []
                for x in blocks(rng.permutation(nblk)):
                    buf.append(x)
                    while buf and fed < nrows:
                        cur = np.concatenate(buf) if len(buf) > 1 else buf[0]
                        buf = []
                        take = min(B - inb, nrows - fed, len(cur), P)
                        piece, rest = cur[:take], cur[take:]
                        r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece, np.float32)).cuda())
                        inb += take
                        fed += take
                        if inb == B or fed == nrows:
                            em.update(r)
                            inb = 0
                        if len(rest):
                            buf = [rest]
                    if fed >= nrows:
                        break
                em.end_epoch()
                log(f'emeans {tag} epoch {e+1}/{epochs} ({time.monotonic()-t0:.0f}s)')
            C = em.finalize()
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
        C_np = C.float().cpu().numpy()
        del C
        torch.cuda.empty_cache()
    finally:
        g.release()

    C_np /= np.maximum(np.linalg.norm(C_np, axis=1, keepdims=True), 1e-12)
    assert np.isfinite(C_np).all() and len(C_np) == k
    np.save(out_path, C_np.astype(np.float32))
    meta = {
        'tag': tag, 'k': k, 'n': n, 'd': d, 'epochs': epochs, 'seed': seed,
        'wall_s': round(time.monotonic() - t0, 2), 'peak_bytes': peak,
    }
    out_path.with_suffix('.fit.json').write_text(json.dumps(meta, indent=1))
    log(f'emeans {tag} DONE:', json.dumps(meta))


if __name__ == '__main__':
    main()
