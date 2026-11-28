"""R2: one MiniLM web-mix panel across eras, with the R1 scorer (no labels, tolerance + recalls)."""
import json, sys, time
from pathlib import Path

import numpy as np

from basemap.ruler import score as S

BENCH = Path('/data2/latent-basemap-research/benchmark-20261019')
DS = BENCH / 'datasets/minilm-mix'
CACHE = DS / 'public-source-cache-rowwise-v5-2m-v3'
ROLES = DS / 'roles-v5'
TRUTH = BENCH / 'truth-2m-public-v2/data-roles/minilm-mix/dev/minilm-mix/dev_queries__ref-heldout'
OUT = Path('/data2/latent-basemap-research/ruler-20261109/r2')
OCT = BENCH / 'matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/N2'
MODELS = {
    'july150m_r0101': Path('/data/latent-basemap/runs/round-0101/queue/artifacts/train-balanced-150m/model.pt'),
    'august_winner': Path('/data/latent-basemap/sandbox/2m-knobs/umap-md000-x4bs16k-winner/model.pt'),
}
PANELS = {'ref_heldout': 1000000, 'proj_4m': 4000000}


def vectors(role):
    return np.load(CACHE / f'{role}.vectors.npy', mmap_mode='r')


def ids(role):
    return np.load(ROLES / f'{role}.stable_ids.npy', mmap_mode='r').astype(np.int64)


def context():
    Q = np.array(vectors('dev_queries'))
    for panel, N in PANELS.items():
        R = np.array(vectors(panel)); assert R.shape[0] == N
        S.build_context(Q, R, ids(panel), (N,), OUT / 'context' / panel)
        if panel == 'ref_heldout':
            ctx = np.load(OUT / 'context' / panel / f'context-{N}.npz')
            print('saved truth reproduced', S.check_context_against_truth(ctx, S.load_truth_dir(TRUTH)), flush=True)


def project():
    import torch
    torch.set_num_threads(int(__import__('os').environ.get('RULER_THREADS', 6)))
    from basemap.coarse.models import forward_global, global_checkpoint
    for name, path in MODELS.items():
        net, meta = global_checkpoint(path, 'cpu')
        assert meta['input_dim'] == 384
        out = OUT / 'coords' / name; out.mkdir(parents=True, exist_ok=True)
        for role in ('dev_queries', 'ref_heldout', 'proj_4m'):
            target = out / f'{role}.npy'
            if target.exists():
                continue
            x = vectors(role); t = time.monotonic()
            z = np.empty((len(x), meta['dimension']), np.float32)
            for a in range(0, len(x), 65536):
                z[a:a + 65536] = forward_global(net, x[a:a + 65536])
            np.save(target, z)
            print(name, role, round(time.monotonic() - t), flush=True)


def coords(name):
    if name == 'october_n2_2m':
        q, h, p = (np.load(OCT / 'coords' / f'{r}.npy', mmap_mode='r') for r in ('dev_queries', 'ref_heldout', 'projection'))
    else:
        q, h, p = (np.load(OUT / 'coords' / name / f'{r}.npy', mmap_mode='r') for r in ('dev_queries', 'ref_heldout', 'proj_4m'))
    return np.array(q, np.float32), {'ref_heldout': h, 'proj_4m': p}


def score():
    Qv = np.array(vectors('dev_queries')); qi = ids('dev_queries'); nq = len(qi)
    names = ['october_n2_2m', *MODELS]
    for name in names:
        qm, refs = coords(name)
        for panel, N in PANELS.items():
            target = OUT / 'per-query' / name / f'{panel}.npz'
            if target.exists():
                continue
            ctx = dict(np.load(OUT / 'context' / panel / f'context-{N}.npz'))
            ri = np.asarray(ids(panel))
            if panel == 'ref_heldout':
                truth = S.load_truth_dir(TRUTH, nq)
            else:
                truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(nq, N, np.int64), cutoff=ctx['cutoff'])
            res, _ = S.score_map(qm, np.array(refs[panel], np.float32), ri, qi, truth, ctx, Qv, np.load(CACHE / f'{panel}.vectors.npy', mmap_mode='r'), {}, {})
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **res)
            print(name, panel, {k: round(float(np.nanmean(v)), 4) for k, v in res.items()}, flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
