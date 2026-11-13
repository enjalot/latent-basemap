"""Queue Q8: container stability at 4M references (OpenAlex and MONET).

  ari <ds>     adjusted Rand index between three seeds over the 4M references: e-means at 150 and 512 (F4 seed 0 plus
               seeds 1 and 2 fitted by `F4_Q8=1 f4 prep`), and Leiden over 8,192 centroids at 150 and 512 (F4's seeds
               0 and 1 plus seed 2 from `F4_Q8=1 f4 leiden`). Each seed refits the centroids too.
  evoc <ds>    EVoC 0.3.2 over the 8,192 (seed 0) and the 262K centroids, masses as weights. EVoC takes no weights,
               so each centroid is repeated round(mass / median mass) times, at least 1 and at most 8, with a jitter
               of 1e-3 in the unit sphere so that copies are not each other's only neighbors; a centroid's label is
               the majority over its copies. Three seeds. Per layer: cluster count, share of reference mass left as
               noise, seed ARI over centroids (noise as its own label), OpenAlex field purity of the clustered
               references, and the share of each query's true 15 nearest in its own container when noise goes to
               the nearest core (by cluster mean) and a point's container is its centroid's.
Outputs: f/q8/<ds>/.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f4 as F4

OUT = F4.ROOT / 'f' / 'q8'


def odir(ds):
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True); return d


def ari(ds):
    from sklearn.metrics import adjusted_rand_score as ARI
    d4 = F4.odir(ds); rec = {}
    for k in (150, 512):
        L = [np.load(d4 / f'emeans-k{k}-s{s}.npz')['ref'][:, 0] for s in (0, 1, 2)]
        rec[f'emeans-{k}'] = [float(ARI(L[a], L[b])) for a, b in ((0, 1), (0, 2), (1, 2))]
        L = []
        for s in (0, 1, 2):
            zc = np.load(d4 / f'leiden-centroid500-s{s}.npz'); ze = np.load(d4 / f'emeans-k8192-s{s}.npz'); L.append(zc[f'k{k}'][ze['ref'][:, 0]])
        rec[f'leiden-centroid500-{k}'] = [float(ARI(L[a], L[b])) for a, b in ((0, 1), (0, 2), (1, 2))]
        print(ds, k, {m: v for m, v in rec.items() if m.endswith(str(k))}, flush=True)
    (odir(ds) / 'ari.json').write_text(json.dumps(rec, indent=1))


def centroid_sets(ds):
    d4 = F4.odir(ds); ze = np.load(d4 / 'emeans-k8192-s0.npz')
    out = {'c8192': (ze['centroids'], ze['ref'][:, 0], ze['query'][:, 0])}
    if ds == 'openalex':
        z = np.load(F4.ROOT / 'c/d1-emeans-5-k262144/kept.npz'); V = z['vectors'].astype(np.float32)
        ref = np.load(F4.ROOT / 'e/e2/exact15-centroids-reference-4000000.npy', mmap_mode='r')[:, 0]; q = np.load(F4.ROOT / 'e/e2/exact15-centroids-query.npy')[:, 0]
    else:
        V = np.load(F4.ROOT / 'e/e3-k262144/live.npz')['vectors'].astype(np.float32)
        ref = np.load(F4.ROOT / 'e/e3-k262144/top15-exact-reference.npy', mmap_mode='r')[:, 0]; q = np.load(F4.ROOT / 'e/e3-k262144/top15-exact-query.npy')[:, 0]
    out['c262k'] = (V, np.asarray(ref), q)
    return out


def evoc(ds):
    import evoc as E
    from sklearn.metrics import adjusted_rand_score as ARI
    T = np.load(F4.odir(ds) / 'truth-top4000.npy')[:, :15].astype(np.int64); field = None
    if ds == 'openalex':
        field = np.load(F4.ROOT / 'l0/labels.npz')['r_field'][:F4.N]
    res = {}
    for name, (C, ref, q) in centroid_sets(ds).items():
        mass = np.bincount(ref, minlength=len(C)).astype(float); live = np.flatnonzero(mass > 0)
        copies = np.clip(np.round(mass[live] / np.median(mass[live])), 1, 8).astype(int); owner = np.repeat(live, copies)
        rng = np.random.default_rng(0); X = C[owner] + rng.normal(0, 1e-3, (len(owner), C.shape[1])).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
        runs = []
        for seed in (0, 1, 2):
            t = time.monotonic(); m = E.EVoC(random_state=seed); m.fit(X); secs = time.monotonic() - t
            layers = []
            for Lc in m.cluster_layers_:
                lab = np.full(len(C), -1, np.int64)
                order = np.lexsort((Lc, owner)); o, l = owner[order], np.asarray(Lc)[order]
                first = np.r_[0, np.flatnonzero(np.diff(o)) + 1]
                for a, b in zip(first, np.r_[first[1:], len(o)]):  # majority label over a centroid's copies
                    v, n = np.unique(l[a:b], return_counts=True); lab[o[a]] = v[np.argmax(n)]
                layers.append(lab)
            runs.append(dict(seconds=secs, layers=layers)); print(ds, name, 'seed', seed, 'layers', len(layers), 'clusters', [int(L.max() + 1) for L in layers], round(secs), 's', flush=True)
        out = []
        for li in range(min(len(r['layers']) for r in runs)):
            Ls = [r['layers'][li] for r in runs]; row = dict(layer=li)
            row['clusters'] = [int(L.max() + 1) for L in Ls]
            row['noise_mass_share'] = [float(mass[L < 0].sum() / mass.sum()) for L in Ls]
            row['seed_ari_centroids_live'] = [float(ARI(Ls[a][live], Ls[b][live])) for a, b in ((0, 1), (0, 2), (1, 2))]
            both = lambda a, b: live[(Ls[a][live] >= 0) & (Ls[b][live] >= 0)]
            row['seed_ari_cores_in_both'] = [float(ARI(Ls[a][both(a, b)], Ls[b][both(a, b)])) for a, b in ((0, 1), (0, 2), (1, 2))]
            L = Ls[0]; core = L >= 0
            if core.any():
                S = np.zeros((int(L.max()) + 1, C.shape[1])); np.add.at(S, L[core], C[core] * mass[core, None]); S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)
                L2 = L.copy(); nz = np.flatnonzero(~core); L2[nz] = np.argmax(C[nz] @ S.T, axis=1)
                pr, qr = L2[ref], L2[q]
                row['true15_share_noise_to_nearest_core'] = float((pr[T] == qr[:, None]).mean())
                pc = L[ref]; ok = pc >= 0
                lq = L[q]; qc = lq >= 0  # queries whose own centroid is a core centroid
                row['true15_share_core_queries_only'] = float((pc[T[qc]] == lq[qc][:, None]).mean()) if qc.any() else None
                row['queries_on_core_centroids'] = float(qc.mean())
                if field is not None:
                    row['field_purity_clustered_refs'] = F4.purity(pc[ok], field[ok])
                    row['field_purity_noise_to_core'] = F4.purity(pr, field)
            out.append(row); print(ds, name, json.dumps(row), flush=True)
        res[name] = dict(points_given_to_evoc=int(len(X)), copies_rule='round(mass / median mass), 1..8, jitter 1e-3', seconds=[r['seconds'] for r in runs], layers=out)
    (odir(ds) / 'evoc.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
